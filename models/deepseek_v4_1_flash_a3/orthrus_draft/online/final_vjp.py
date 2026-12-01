# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reverse the packed draft's final RMSNorm and four-stream mHC collapse."""

from dataclasses import dataclass
from time import perf_counter


def make_packed_head_norm_vjp(rows, hidden, copies, epsilon, *, add_residual=False):
    """Differentiate a rounded mHC collapse followed by frozen RMSNorm."""
    import pypto.language as pl
    from ...hc import hc_head

    @pl.jit.inline(auto_scope=False)
    def reverse(
        streams: pl.Tensor[[rows, copies, hidden], pl.FP32],
        premix: pl.Tensor,
        gamma: pl.Tensor[[hidden], pl.BF16],
        grad_normed: pl.Tensor[[rows, hidden], pl.FP32],
        residual: pl.Tensor,
        grad_streams: pl.Out[pl.Tensor[[rows, copies, hidden], pl.FP32]],
        grad_premix: pl.Out[pl.Tensor[[rows, 16], pl.FP32]],
        active: pl.Scalar[pl.INT32],
    ):
        collapsed = pl.create_tensor([rows, hidden], dtype=pl.BF16)
        hc_head(streams, premix, collapsed)
        flat = pl.reshape(streams, [rows * copies, hidden])
        gradients = pl.reshape(grad_streams, [rows * copies, hidden])
        with pl.spmd(active, name_hint="orthrus_packed_head_norm_vjp"):
            row = pl.tile.get_block_idx()
            x = pl.reshape(pl.cast(pl.slice(collapsed, [1, hidden], [row, 0]), pl.FP32), [8, hidden // 8])
            weight = pl.reshape(pl.cast(gamma, pl.FP32), [8, hidden // 8])
            dy = pl.reshape(pl.slice(grad_normed, [1, hidden], [row, 0]), [8, hidden // 8])
            scaled = pl.mul(weight, dy)
            ones = pl.full([8, 8], dtype=pl.FP32, value=1.)
            squares = pl.row_expand_mul(ones, pl.row_sum(pl.mul(x, x)))
            mean = pl.mul(pl.row_sum(pl.transpose(squares, 0, 1)), 1. / hidden)
            inv = pl.rsqrt(pl.add(mean, epsilon), high_precision=True)
            dot_strips = pl.row_expand_mul(ones, pl.row_sum(pl.mul(x, scaled)))
            dot = pl.row_sum(pl.transpose(dot_strips, 0, 1))
            correction = pl.mul(pl.mul(pl.mul(inv, inv), inv), pl.mul(dot, 1. / hidden))
            value = pl.sub(pl.row_expand_mul(scaled, inv), pl.row_expand_mul(x, correction))
            incoming = pl.reshape(value, [1, hidden])
            coefficients = pl.tile.full([1, 16], dtype=pl.FP32, value=0.)
            for stream in pl.range(copies):
                index = row * copies + stream
                activation = pl.slice(flat, [1, hidden], [index, 0])
                dstream = pl.mul(incoming, pl.read(premix, [row, stream]))
                if add_residual:
                    dstream = pl.add(dstream, pl.slice(residual, [1, hidden], [index, 0]))
                gradients[index:index + 1, :] = dstream
                product = pl.reshape(pl.mul(incoming, activation), [8, hidden // 8])
                dot_strips = pl.row_expand_mul(ones, pl.row_sum(product))
                dot = pl.row_sum(pl.transpose(dot_strips, 0, 1))
                pl.tile.write(coefficients, [0, stream], pl.read(dot, [0, 0]))
            pl.store(coefficients, [row, 0], grad_premix)
        return grad_streams, grad_premix

    return reverse


def make_packed_final_vjp(rows, hidden, copies, dp, tp, epsilon, *, output_rows=None):
    import pypto.language as pl

    output_rows = rows if output_rows is None else output_rows
    activation_rows = min(rows, output_rows)
    reverse = make_packed_head_norm_vjp(activation_rows, hidden, copies, epsilon)

    @pl.jit(auto_scope=False)
    def rank_vjp(
        streams: pl.Tensor[[activation_rows, copies, hidden], pl.FP32],
        premix: pl.Tensor[[activation_rows, copies], pl.FP32],
        gamma: pl.Tensor[[hidden], pl.BF16],
        grad_normed: pl.Tensor[[rows, hidden], pl.FP32],
        grad_streams: pl.Out[pl.Tensor[[output_rows, copies, hidden], pl.FP32]],
        grad_premix: pl.Out[pl.Tensor[[output_rows, 16], pl.FP32]],
        active: pl.Scalar[pl.INT32],
    ):
        dx = pl.slice(grad_streams, [activation_rows, copies, hidden], [0, 0, 0])
        dc = pl.slice(grad_premix, [activation_rows, 16], [0, 0])
        incoming = pl.slice(grad_normed, [activation_rows, hidden], [0, 0])
        reverse(streams, premix, gamma, incoming, incoming, dx, dc, active)
        flat = pl.reshape(grad_streams, [output_rows * copies, hidden])
        if active < output_rows:
            for extra in pl.spmd(output_rows - active, name_hint="orthrus_pad_terminal_vjp"):
                token = active + extra
                grad_premix[token:token + 1, :] = pl.full([1, 16], dtype=pl.FP32, value=0.)
                for stream in pl.range(copies):
                    row = token * copies + stream
                    flat[row:row + 1, :] = pl.full([1, hidden], dtype=pl.FP32, value=0.)
        return grad_streams, grad_premix

    @pl.jit.host
    def dispatch(
        streams: pl.Tensor[[dp, activation_rows, copies, hidden], pl.FP32],
        premix: pl.Tensor[[dp, activation_rows, copies], pl.FP32],
        gamma: pl.Tensor[[dp, hidden], pl.BF16],
        grad_normed: pl.Tensor[[dp, rows, hidden], pl.FP32],
        grad_streams: pl.Out[pl.Tensor[[dp, output_rows, copies, hidden], pl.FP32]],
        grad_premix: pl.Out[pl.Tensor[[dp, output_rows, 16], pl.FP32]],
        owner: pl.Scalar[pl.INT32],
        active: pl.Scalar[pl.INT32],
    ):
        replica = owner // tp
        rank_vjp(streams[replica], premix[replica], gamma[replica], grad_normed[replica],
                 grad_streams[replica], grad_premix[replica], active, device=owner)

    return dispatch


@dataclass(frozen=True)
class PackedFinalGradient:
    """Gradients at the last draft layer output, retained on the DP owner."""

    owner: int
    rows: int
    streams: object
    premix: object
    seconds: float


class PackedFinalVJP:
    def __init__(self, proposer, lm_head, graph, *, output_rows=None):
        import torch
        from pypto.runtime import DeviceTensor, StackedDeviceTensor

        self.runtime, self.config, self.graph = proposer.runtime, proposer.config, graph
        self.lm_head = lm_head
        self.owners = lm_head.loss.owners
        output_rows = lm_head.loss.rows if output_rows is None else output_rows
        self.rows = min(lm_head.loss.rows, output_rows)
        self.tensor, self.stacked = DeviceTensor, StackedDeviceTensor
        self.streams = [self._leading_rows(proposer.ranks[rank]["x_hc"]) for rank in self.owners]
        self.premix = [self._leading_rows(proposer.ranks[rank]["pre_mix"]) for rank in self.owners]
        self.gamma = self._stack([proposer.ranks[rank]["final_norm_weight"] for rank in self.owners])
        self.grad_normed = self._stack([lm_head.output.shards[rank] for rank in self.owners])

        def allocate(shape):
            return self._stack([self.runtime.alloc_tensor(shape, torch.float32, worker_id=rank)
                                for rank in self.owners])

        self.grad_streams = allocate((output_rows, *self.streams[0].shape[1:]))
        self.grad_premix = allocate((output_rows, 16))

    def _leading_rows(self, value):
        return self.tensor(value.data_ptr, (self.rows, *value.shape[1:]), value.dtype,
                           buffer=value.buffer, byte_offset=value.byte_offset)

    def _stack(self, shards):
        return self.stacked(shards, (len(shards), *shards[0].shape), self.owners)

    def __call__(self, student, head_gradient):
        owner = student.owner
        if (student.final_state is None or head_gradient.owner != owner
                or not 0 < head_gradient.rows <= min(self.rows, student.rows)):
            raise ValueError("Packed final VJP requires captured activations and their LM head gradient")
        replica = self.owners.index(owner)
        if head_gradient.gradient is not self.lm_head.output.shards[owner]:
            raise ValueError("Packed final VJP requires the resident LM head input gradient")
        streams, premix = list(self.streams), list(self.premix)
        streams[replica] = self._leading_rows(student.final_state.streams)
        premix[replica] = self._leading_rows(student.final_state.premix)
        start = perf_counter()
        self.runtime.run(self.graph, self._stack(streams), self._stack(premix), self.gamma,
                         self.grad_normed, self.grad_streams, self.grad_premix, owner,
                         head_gradient.rows, config=self.config)
        return PackedFinalGradient(owner, head_gradient.rows, self.grad_streams.shards[replica],
                                   self.grad_premix.shards[replica], perf_counter() - start)
