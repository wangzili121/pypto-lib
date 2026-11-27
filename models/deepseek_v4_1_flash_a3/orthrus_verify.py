# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resolve greedy verification and journal touched resident A3 cache slices."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from . import config as C


@dataclass(frozen=True)
class Verification:
    """Emitted tokens end with the pending correction or bonus token."""

    tokens: tuple[int, ...]
    accepted: int

    @classmethod
    def resolve(cls, candidates, predictions):
        if len(predictions) != len(candidates) + 1:
            raise ValueError("Verification requires one target prediction per input row")
        accepted = 0
        for candidate, prediction in zip(candidates, predictions):
            if candidate != prediction:
                break
            accepted += 1
        return cls((*candidates[:accepted], predictions[accepted]), accepted)


_WINDOW = ("window_cache", "window_scales")
_COMPRESSED = ("compressed_cache", "compressed_scales", "index_cache", "index_scales")


def _page_intervals(start, end, base):
    while start < end:
        page, first = divmod(start, C.BLOCK_SIZE)
        width = min(end - start, C.BLOCK_SIZE - first)
        yield base + page, slice(first, first + width)
        start += width


def cache_regions(cache, *, start, end, base, slot):
    """Yield source-local views covering all writes of an A3 verifier dispatch."""
    for name in _WINDOW:
        for page, rows in _page_intervals(start, end, base):
            for source in range(cache[name].shape[0]):
                yield name, cache[name][source, page, rows]
    for source, layer in enumerate(C.FLASH.kv_source_layer_ids):
        ratio = C.FLASH.compress_ratios[layer]
        for page, rows in _page_intervals(start // ratio, end // ratio, base):
            for name in _COMPRESSED:
                yield name, cache[name][source, page, rows]
    state = cache["state_cache"]
    for source in range(state.shape[0]):
        yield "state_cache", state[source, slot]


@dataclass
class _CacheJournal:
    runtime: object
    rank_copies: dict

    def restore(self):
        def restore_rank(item):
            rank, records = item
            for address, offset, snapshot in records:
                self.runtime.copy_to(address, snapshot.data_ptr(), snapshot.nbytes, dst_offset=offset, worker_id=rank)

        with ThreadPoolExecutor(max_workers=C.TP_SIZE) as workers:
            list(workers.map(restore_rank, self.rank_copies.items()))


def snapshot_verifier_cache(graphs, record, rows, pages_per_slot):
    """Save pre-verification bytes for the request's TP group."""
    handle = record.handle
    owner = handle.dp * C.TP_SIZE

    def save_rank(rank):
        cache = graphs.host_cache[rank]
        records = []
        for name, view in cache_regions(
            cache, start=record.committed, end=record.committed + rows,
            base=handle.slot * pages_per_slot, slot=handle.slot,
        ):
            snapshot = torch.empty_like(view)
            address = graphs.ranks[0][rank][name].data_ptr
            offset = view.data_ptr() - cache[name].data_ptr()
            graphs.runtime.copy_from(snapshot.data_ptr(), address, snapshot.nbytes, src_offset=offset, worker_id=rank)
            records.append((address, offset, snapshot))
        return rank, records

    with ThreadPoolExecutor(max_workers=C.TP_SIZE) as workers:
        copies = dict(workers.map(save_rank, range(owner, owner + C.TP_SIZE)))
    return _CacheJournal(graphs.runtime, copies)
