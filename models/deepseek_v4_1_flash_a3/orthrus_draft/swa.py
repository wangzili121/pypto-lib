# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Orthrus attention over read-only V4.1 SWA pages and the draft block."""

BLOCK = 32
WINDOW = 128
HEAD_DIM = 512


def swa_spans(page_table, anchor: int, physical_pages: int, *, stride_rows=WINDOW, offset_rows=0):
    """Lower an anchor's logical SWA window to two (destination, source, length) spans."""
    if anchor < 0 or physical_pages <= 0 or not 0 <= offset_rows <= stride_rows - WINDOW:
        raise ValueError("invalid SWA anchor or pool capacity")
    start = max(0, anchor - WINDOW)
    row = start
    spans = []
    while row < anchor:
        logical, offset = divmod(row, WINDOW)
        if logical >= len(page_table) or not 0 <= page_table[logical] < physical_pages:
            raise ValueError("committed SWA row has no physical page")
        length = min(WINDOW - offset, anchor - row)
        spans.append((row - start, page_table[logical] * stride_rows + offset_rows + offset, length))
        row += length
    return tuple(spans + [(0, 0, 0)] * (2 - len(spans)))


def make_swa_attention(
    heads: int, *, token_major_query: bool = False, fused: bool = False,
    block_size: int = BLOCK, dense_window: bool = False,
):
    import pypto.language as pl

    if block_size not in (4, 8, 16, BLOCK):
        raise ValueError("Orthrus Attention block width must be 4, 8, 16 or 32")
    if fused:
        if block_size != BLOCK:
            raise ValueError("The legacy fused SWA accepts K32")
        return _make_fused_swa_attention(heads, token_major_query=token_major_query)

    # Cube needs complete 16-column fractals. Mask unused temporary columns.
    block_columns = max(16, block_size)
    score_rows = max(8, block_size)
    last_live_column = float(block_size - 1)

    masked_logit = -1e30

    @pl.jit
    def attention(
        query: pl.Tensor,
        pages: pl.Tensor,
        spans: pl.Tensor,
        temporary: pl.Tensor[[block_columns, HEAD_DIM], pl.BF16],
        history_bias: pl.Tensor,
        sink: pl.Tensor,
        zeros: pl.Tensor,
        output: pl.Out[pl.Tensor],
        lse: pl.Out[pl.Tensor],
    ):
        # Run Cube and Vector tasks with explicit device-memory dependencies.
        # The former mixed-core SWA produced intermittent output errors.
        local_scores = pl.create_tensor([heads * score_rows, WINDOW], dtype=pl.FP32)
        block_scores = pl.create_tensor([heads * score_rows, block_columns], dtype=pl.FP32)
        local_high = pl.create_tensor([heads * score_rows, WINDOW], dtype=pl.BF16)
        local_low = pl.create_tensor([heads * score_rows, WINDOW], dtype=pl.BF16)
        block_high = pl.create_tensor([heads * score_rows, block_columns], dtype=pl.BF16)
        block_low = pl.create_tensor([heads * score_rows, block_columns], dtype=pl.BF16)
        if score_rows > block_size:
            padded_lse = pl.create_tensor([heads * score_rows, 1], dtype=pl.FP32)
        with pl.spmd(heads, name_hint="orthrus_v41_swa_qk"):
            head = pl.tile.get_block_idx()
            if dense_window:
                history = pl.slice(pages, [WINDOW, HEAD_DIM], [0, 0])
            else:
                history = pl.create_l1([WINDOW, HEAD_DIM], pl.BF16)
                history = pl.gather_row(
                    history, zeros, [0, 0], [0, 0], [WINDOW, HEAD_DIM]
                )
                for span in pl.range(2):
                    dst = pl.cast(pl.read(spans, [span, 0]), pl.INDEX)
                    src = pl.cast(pl.read(spans, [span, 1]), pl.INDEX)
                    length = pl.cast(pl.read(spans, [span, 2]), pl.INDEX)
                    if length > 0:
                        history = pl.gather_row(
                            history, pages, [dst, 0], [src, 0], [WINDOW, HEAD_DIM],
                            valid_shape=[length, HEAD_DIM],
                        )

            row = head * score_rows
            if token_major_query:
                q = pl.slice(query, [block_size, HEAD_DIM], [0, head * HEAD_DIM])
            else:
                q = pl.slice(query, [block_size, HEAD_DIM], [head * block_size, 0])
            local_scores[row:row + block_size, :] = pl.matmul(q, history, b_trans=True, out_dtype=pl.FP32)
            block_scores[row:row + block_size, :] = pl.matmul(q, temporary, b_trans=True, out_dtype=pl.FP32)
            if score_rows > block_size:
                local_scores[row + block_size:row + score_rows, :] = pl.full([block_size, WINDOW], pl.FP32, value=0.)
                block_scores[row + block_size:row + score_rows, :] = pl.full([block_size, block_columns], pl.FP32, value=0.)
        with pl.spmd(heads, name_hint="orthrus_v41_swa_softmax"):
            head = pl.tile.get_block_idx()
            row = head * score_rows
            local = pl.mul(pl.slice(local_scores, [score_rows, WINDOW], [row, 0]), HEAD_DIM ** -0.5)
            local = pl.col_expand_add(local, history_bias)
            block = pl.mul(pl.slice(block_scores, [score_rows, block_columns], [row, 0]), HEAD_DIM ** -0.5)
            if block_size == 8:
                legacy_mask = pl.full([1, block_columns], dtype=pl.FP32, value=0.0)
                legacy_mask[0:1, 8:16] = pl.full([1, 8], dtype=pl.FP32, value=masked_logit)
                block = pl.col_expand_add(block, legacy_mask)
            elif block_size < block_columns:
                columns = pl.arange(0, [1, block_columns], dtype=pl.INT32)
                padding = pl.cmp(pl.cast(columns, pl.FP32), last_live_column, cmp_type=4)
                mask = pl.mul(padding, masked_logit)
                block = pl.col_expand_add(block, mask)
            sink_value = pl.read(sink, [head])
            # Normalize all visible rows together. The sink has zero value.
            ref = pl.maximum(pl.maximum(pl.row_max(local), pl.row_max(block)), sink_value)
            local_exp = pl.exp(pl.row_expand_sub(local, ref))
            block_exp = pl.exp(pl.row_expand_sub(block, ref))
            sink_exp = pl.exp(pl.add(pl.neg(ref), sink_value))
            total = pl.add(pl.add(pl.row_sum(local_exp), pl.row_sum(block_exp)), sink_exp)
            p_local = pl.row_expand_div(local_exp, total)
            p_block = pl.row_expand_div(block_exp, total)
            local_hi = pl.cast(p_local, pl.BF16, mode="rint")
            block_hi = pl.cast(p_block, pl.BF16, mode="rint")
            # One BF16 probability rounding failed the near-zero error gate.
            # Accumulate its residual with a second BF16 Cube multiplication.
            local_lo = pl.cast(pl.sub(p_local, pl.cast(local_hi, pl.FP32)), pl.BF16, mode="rint")
            block_lo = pl.cast(pl.sub(p_block, pl.cast(block_hi, pl.FP32)), pl.BF16, mode="rint")
            local_high[row:row + score_rows, :] = local_hi
            local_low[row:row + score_rows, :] = local_lo
            block_high[row:row + score_rows, :] = block_hi
            block_low[row:row + score_rows, :] = block_lo
            normalizer = pl.add(ref, pl.log(total))
            if score_rows > block_size:
                padded_lse[row:row + score_rows, 0:1] = normalizer
            else:
                lse[row:row + block_size, 0:1] = normalizer
        if score_rows > block_size:
            flat_lse = pl.reshape(lse, [1, heads * block_size])
            with pl.spmd((heads + 1) // 2, name_hint="orthrus_v41_swa_compact_lse"):
                pair = pl.tile.get_block_idx()
                values = pl.tile.full([1, 8], dtype=pl.FP32, value=0.)
                live = pl.min(8, heads * block_size - pair * 8)
                for lane in pl.range(live):
                    source = (pair * 2 + lane // block_size) * score_rows + lane % block_size
                    pl.tile.write(values, [0, lane], pl.read(padded_lse, [source, 0]))
                pl.store(pl.set_validshape(values, 1, live), [0, pair * 8], flat_lse)
        with pl.spmd(heads, name_hint="orthrus_v41_swa_pv"):
            head = pl.tile.get_block_idx()
            if dense_window:
                history = pl.slice(pages, [WINDOW, HEAD_DIM], [0, 0])
            else:
                history = pl.create_l1([WINDOW, HEAD_DIM], pl.BF16)
                history = pl.gather_row(
                    history, zeros, [0, 0], [0, 0], [WINDOW, HEAD_DIM]
                )
                for span in pl.range(2):
                    dst = pl.cast(pl.read(spans, [span, 0]), pl.INDEX)
                    src = pl.cast(pl.read(spans, [span, 1]), pl.INDEX)
                    length = pl.cast(pl.read(spans, [span, 2]), pl.INDEX)
                    if length > 0:
                        history = pl.gather_row(
                            history, pages, [dst, 0], [src, 0], [WINDOW, HEAD_DIM],
                            valid_shape=[length, HEAD_DIM],
                        )

            row = head * score_rows
            local_hi = pl.slice(local_high, [block_size, WINDOW], [row, 0])
            local_lo = pl.slice(local_low, [block_size, WINDOW], [row, 0])
            block_hi = pl.slice(block_high, [block_size, block_columns], [row, 0])
            block_lo = pl.slice(block_low, [block_size, block_columns], [row, 0])
            value = pl.matmul(local_hi, history, out_dtype=pl.FP32)
            value = pl.matmul_acc(value, block_hi, temporary)
            value = pl.matmul_acc(value, local_lo, history)
            target = head * block_size
            output[target:target + block_size, :] = pl.matmul_acc(value, block_lo, temporary)
        return output, lse

    return attention


def _make_fused_swa_attention(heads: int, *, token_major_query: bool = False):
    import pypto.language as pl

    @pl.jit
    def attention(
        query: pl.Tensor,
        pages: pl.Tensor,
        spans: pl.Tensor,
        temporary: pl.Tensor,
        history_bias: pl.Tensor,
        sink: pl.Tensor,
        zeros: pl.Tensor,
        output: pl.Out[pl.Tensor],
        lse: pl.Out[pl.Tensor],
    ):
        # The anchor's committed SWA window intersects at most two 128-row pages.
        # Only those rows are copied to L1. The cache plane has no output binding.
        with pl.spmd(heads, name_hint="orthrus_v41_swa"):
            head = pl.tile.get_block_idx()
            history = pl.create_l1([WINDOW, HEAD_DIM], pl.BF16)
            history = pl.gather_row(
                history, zeros, [0, 0], [0, 0], [WINDOW, HEAD_DIM]
            )
            for span in pl.range(2):
                dst = pl.cast(pl.read(spans, [span, 0]), pl.INDEX)
                src = pl.cast(pl.read(spans, [span, 1]), pl.INDEX)
                length = pl.cast(pl.read(spans, [span, 2]), pl.INDEX)
                if length > 0:
                    history = pl.gather_row(
                        history, pages, [dst, 0], [src, 0], [WINDOW, HEAD_DIM],
                        valid_shape=[length, HEAD_DIM],
                    )

            row = head * BLOCK
            if token_major_query:
                q = pl.slice(query, [BLOCK, HEAD_DIM], [0, head * HEAD_DIM])
            else:
                q = pl.slice(query, [BLOCK, HEAD_DIM], [row, 0])
            local = pl.mul(pl.matmul(q, history, b_trans=True, out_dtype=pl.FP32), HEAD_DIM ** -0.5)
            local = pl.col_expand_add(local, history_bias)
            block = pl.mul(pl.matmul(q, temporary, b_trans=True, out_dtype=pl.FP32), HEAD_DIM ** -0.5)
            sink_value = pl.read(sink, [head])
            # Normalize all visible rows together. The sink has zero value.
            ref = pl.maximum(pl.maximum(pl.row_max(local), pl.row_max(block)), sink_value)
            local_exp = pl.exp(pl.row_expand_sub(local, ref))
            block_exp = pl.exp(pl.row_expand_sub(block, ref))
            sink_exp = pl.exp(pl.add(pl.neg(ref), sink_value))
            total = pl.add(pl.add(pl.row_sum(local_exp), pl.row_sum(block_exp)), sink_exp)
            p_local = pl.row_expand_div(local_exp, total)
            p_block = pl.row_expand_div(block_exp, total)
            local_hi = pl.cast(p_local, pl.BF16, mode="rint")
            block_hi = pl.cast(p_block, pl.BF16, mode="rint")
            # One BF16 probability rounding failed the near-zero error gate.
            # Accumulate its residual with a second BF16 Cube multiplication.
            local_lo = pl.cast(pl.sub(p_local, pl.cast(local_hi, pl.FP32)), pl.BF16, mode="rint")
            block_lo = pl.cast(pl.sub(p_block, pl.cast(block_hi, pl.FP32)), pl.BF16, mode="rint")
            value = pl.matmul(local_hi, history, out_dtype=pl.FP32)
            value = pl.matmul_acc(value, block_hi, temporary)
            value = pl.matmul_acc(value, local_lo, history)
            output[row:row + BLOCK, 0:HEAD_DIM] = pl.matmul_acc(value, block_lo, temporary)
            lse[row:row + BLOCK, 0:1] = pl.add(ref, pl.log(total))
        return output, lse

    return attention
