# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Merge per-query compressed history into the V4.1 SWA and draft-block output."""


from .swa import BLOCK, HEAD_DIM

TOPK = 512
TILE = 128
HEAD_TILE = 16
PARTS = TOPK // TILE


def make_sparse_attention(*, head_major_swa=False, block_size=BLOCK, gathered_selection=False, shared_prefix=False):
    import pypto.language as pl

    gathered_stride = 0 if shared_prefix else TOPK
    compact = shared_prefix and block_size == 4

    # At K4 the standalone layout was faster on A3. Wider blocks avoid the
    # intermediate global-memory write by gathering in the merge task.
    fuse_layout = head_major_swa and block_size > 4

    @pl.jit
    def attend(
        query: pl.Tensor, pages: pl.Tensor, rows: pl.Tensor, lengths: pl.Tensor,
        bias: pl.Tensor, zeros: pl.Tensor, local_output: pl.Tensor, local_lse: pl.Tensor,
        output: pl.Out[pl.Tensor], lse: pl.Out[pl.Tensor],
    ):
        segment_output = pl.create_tensor([block_size * PARTS * HEAD_TILE, HEAD_DIM], dtype=pl.FP32)
        segment_lse = pl.create_tensor([block_size * PARTS * HEAD_TILE, 1], dtype=pl.FP32)
        if head_major_swa and not fuse_layout:
            local_values = pl.create_tensor([block_size * HEAD_TILE, HEAD_DIM], dtype=pl.FP32)
            lse_rows = pl.create_tensor([block_size, HEAD_TILE], dtype=pl.FP32)
            with pl.spmd(block_size, name_hint="orthrus_v41_swa_layout"):
                token = pl.tile.get_block_idx()
                lse_row = pl.tile.full([1, HEAD_TILE], pl.FP32, value=0.0)
                for head in pl.range(HEAD_TILE):
                    source = head * block_size + token
                    dest = token * HEAD_TILE + head
                    local_values[dest:dest + 1, :] = local_output[source:source + 1, :]
                    pl.tile.write(lse_row, [0, head], pl.read(local_lse, [source, 0]))
                pl.store(lse_row, [token, 0], lse_rows)
            local_logsumexp = pl.reshape(lse_rows, [block_size * HEAD_TILE, 1])
        else:
            local_values = local_output
            local_logsumexp = local_lse
        # Part-major dispatch skips empty segments in the four-row shared bank.
        # Wider blocks keep token-major dispatch for a full prefix.
        if compact:
            prefix = pl.cast(pl.read(lengths, [0]), pl.INDEX)
            scheduled_parts = pl.max(1, (prefix + TILE - 1) // TILE)
        else:
            scheduled_parts = PARTS
        with pl.spmd(block_size * scheduled_parts, name_hint="orthrus_v41_compressed"):
            task = pl.tile.get_block_idx()
            if compact:
                token, part = task % block_size, task // block_size
            else:
                token, part = task // PARTS, task % PARTS
            offset = part * TILE
            count = pl.cast(pl.read(lengths, [token]), pl.INDEX)
            if offset < count:
                kv = pl.create_l1([TILE, HEAD_DIM], pl.BF16)
                if gathered_selection:
                    source = token * gathered_stride + offset
                    kv = pl.gather_row(kv, pages, [0, 0], [source, 0], [TILE, HEAD_DIM])
                else:
                    kv = pl.gather_row(kv, zeros, [0, 0], [0, 0], [TILE, HEAD_DIM])
                    for row in pl.range(pl.min(TILE, count - offset)):
                        physical = pl.cast(pl.read(rows, [token, offset + row]), pl.INDEX)
                        kv = pl.gather_row(kv, pages, [row, 0], [physical, 0], [1, HEAD_DIM])
                q = pl.slice(query, [HEAD_TILE, HEAD_DIM], [token * HEAD_TILE, 0])
                scores = pl.mul(pl.matmul(q, kv, b_trans=True, out_dtype=pl.FP32), HEAD_DIM ** -0.5)
                scores = pl.col_expand_add(scores, pl.slice(bias, [1, TILE], [token, offset]))
                ref = pl.row_max(scores)
                numerator = pl.exp(pl.row_expand_sub(scores, ref))
                denom = pl.row_sum(numerator)
                probability = pl.row_expand_div(numerator, denom)
                high = pl.cast(probability, pl.BF16, mode="rint")
                low = pl.cast(pl.sub(probability, pl.cast(high, pl.FP32)), pl.BF16, mode="rint")
                dst = (token * PARTS + part) * HEAD_TILE
                value = pl.matmul(high, kv, out_dtype=pl.FP32)
                segment_output[dst:dst + HEAD_TILE, 0:HEAD_DIM] = pl.matmul_acc(value, low, kv)
                segment_lse[dst:dst + HEAD_TILE, 0:1] = pl.add(ref, pl.log(denom))

        with pl.spmd(block_size, name_hint="orthrus_v41_compressed_merge"):
            token = pl.tile.get_block_idx()
            start = token * HEAD_TILE
            count = pl.cast(pl.read(lengths, [token]), pl.INDEX)
            if fuse_layout:
                # Gather the SWA rows into the merger's UB tile.
                merged = pl.create_tile([HEAD_TILE, HEAD_DIM], dtype=pl.FP32)
                lse_row = pl.tile.full([1, HEAD_TILE], pl.FP32, value=0.0)
                for head in pl.range(HEAD_TILE):
                    swa_row = head * block_size + token
                    swa_value = pl.load(local_output, [swa_row, 0], [1, HEAD_DIM])
                    merged = pl.tile.assemble(merged, swa_value, [head, 0])
                    pl.tile.write(lse_row, [0, head], pl.read(local_lse, [swa_row, 0]))
                merged_lse = pl.reshape(lse_row, [HEAD_TILE, 1])
            else:
                merged = pl.load(local_values, [start, 0], [HEAD_TILE, HEAD_DIM])
                merged_lse = pl.load(local_logsumexp, [start, 0], [HEAD_TILE, 1])
            for part in pl.range(PARTS):
                if part * TILE < count:
                    source = (token * PARTS + part) * HEAD_TILE
                    segment_value = pl.load(segment_output, [source, 0], [HEAD_TILE, HEAD_DIM])
                    segment_logsumexp = pl.load(segment_lse, [source, 0], [HEAD_TILE, 1])
                    # Local LSE already accounts for the sink, exactly once.
                    common = pl.maximum(merged_lse, segment_logsumexp)
                    left = pl.exp(pl.sub(merged_lse, common))
                    right = pl.exp(pl.sub(segment_logsumexp, common))
                    total = pl.add(left, right)
                    merged = pl.row_expand_div(
                        pl.add(pl.row_expand_mul(merged, left), pl.row_expand_mul(segment_value, right)), total,
                    )
                    merged_lse = pl.add(common, pl.log(total))
            pl.store(merged, [start, 0], output)
            pl.store(merged_lse, [start, 0], lse)
        return output, lse

    return attend
