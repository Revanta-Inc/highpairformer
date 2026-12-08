"""Launch geometry for the shared Metal SIMD attention shader."""

from typing import NamedTuple


class AttentionTile(NamedTuple):
    queries_per_simdgroup: int
    keys_per_tile: int
    padded_head_width: int
    simdgroups_per_threadgroup: int
    register_q: bool = False

    @property
    def queries_per_threadgroup(self) -> int:
        return self.queries_per_simdgroup * self.simdgroups_per_threadgroup

    def full_tiles(self, width: int, sq: int, sk: int) -> bool:
        return width == self.padded_head_width and sq % self.queries_per_simdgroup == 0 and sk % self.keys_per_tile == 0


class AttentionBwdTile(NamedTuple):
    queries_per_tile: int
    keys_per_tile: int
    padded_head_width: int
    simdgroups_per_threadgroup: int
    register_tile: bool = False


def simd_attention_bwd_dq_tile(width: int) -> AttentionBwdTile:
    """Launch geometry for ``ATTENTION_BWD_DQ`` keeping threadgroup memory under 32 KiB."""
    dp = (width + 7) // 8 * 8
    if dp <= 32:
        return AttentionBwdTile(64, 32, dp, 8, register_tile=True)
    if dp <= 64:
        return AttentionBwdTile(32, 32, dp, 4, register_tile=False)
    return AttentionBwdTile(16, 16, dp, 2, register_tile=False)


def simd_attention_bwd_dkdv_tile(width: int, dtype: str) -> AttentionBwdTile:
    """Launch geometry for ``ATTENTION_BWD_DKDV`` keeping threadgroup memory under 32 KiB."""
    dp = (width + 7) // 8 * 8
    if dp <= 32:
        return AttentionBwdTile(32, 32, dp, 4, register_tile=True)
    if dp <= 64:
        return AttentionBwdTile(16, 32, dp, 4, register_tile=False)
    bq = 16 if dtype == "half" else 8
    return AttentionBwdTile(bq, 16, dp, 2, register_tile=False)


def attention_bwd_groups(batch: int, rows: int, heads: int, sq: int, sk: int) -> int:
    """Choose pair-row group count for partial ``dBias`` accumulation (SLC-friendly <= 16 MiB)."""
    if rows <= 1:
        return 1
    per_group_bytes = max(1, batch * heads * sq * sk * 4)
    max_mem_groups = max(1, (16 << 20) // per_group_bytes)
    target = max(1, min(16, (rows + 3) // 4))
    return min(rows, max_mem_groups, target)


def simd_attention_tile(width: int, dtype: str, sq: int, *, stats: bool, register_q: bool = False) -> AttentionTile:
    dp = (width + 7) // 8 * 8
    if register_q:
        bq, bk = 64, 32
    elif not stats and dp <= 48:
        bq, bk = (32, 16) if dtype == "bfloat" and dp > 32 else (64, 32)
    elif dp <= 32:
        bq, bk = 64, 32
    elif dp <= 48:
        bq, bk = (32, 32) if dtype == "float" else (32, 16)
    elif dp <= 64:
        if dtype == "half":
            bq, bk = 32, 16
        elif dtype == "bfloat":
            bq, bk = 32, 32
        else:
            # At D=64 the 64x32 tile reuses K/V across 64 queries and uses 32 KiB of threadgroup memory.
            bq = 64 if width == 64 and sq >= 64 else 16
            bk = 32
    else:
        bq, bk = 16, 16
    return AttentionTile(8, bk, dp, bq // 8, register_q)
