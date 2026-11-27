# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serving contract for packed A3 requests."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from models.deepseek_v4_1_flash_a3 import config as c
from models.deepseek_v4_1_flash_a3.host import prepare_prefill_inputs
from models.deepseek_v4_1_flash_a3.orthrus_verify import cache_regions
from models.deepseek_v4_1_flash_a3.packed import PackedSession
from models.deepseek_v4_1_flash_a3.weights import ENGRAM_K


@pytest.mark.parametrize("finish_b", [True, False])
def test_packed_prefill_returns_completed_requests_and_expires_released_handles(finish_b):
    capacity = c.BLOCK_SIZE
    context = 2 * c.BLOCK_SIZE
    slots = 2
    template = prepare_prefill_inputs(
        torch.empty(0, c.FLASH.hidden_size, dtype=torch.bfloat16),
        capacity, max_seq_len=context, request_slots=slots,
    )
    fields = (
        "embedding", "position_ids", "logit_rows", "engram_lookup", "window_slots", "window_indices",
        "c1a_index_block_table", "c2a_index_block_table", "state_block_table",
    )
    inputs = {name: template[name] for name in fields}
    staging = {"prefill_" + name: torch.stack((value, value)) for name, value in inputs.items()}
    device_inputs = [{name: value.clone() for name, value in inputs.items()} for _ in range(c.TP_SIZE)]
    device_logits = torch.zeros(slots, 3, dtype=torch.float32)
    initial_cache = torch.zeros(1, slots * context // capacity, capacity, dtype=torch.bfloat16)
    device_cache = initial_cache.clone()
    ranks = [{name: SimpleNamespace(data_ptr=field.data_ptr()) for name, field in image.items()}
             for image in device_inputs]
    ranks[0]["logits"] = SimpleNamespace(data_ptr=device_logits.data_ptr())
    ranks[0]["window_cache"] = SimpleNamespace(data_ptr=device_cache.data_ptr())

    def copy_to(dst, src, size, *, worker_id, dst_offset=0):
        ctypes.memmove(dst + dst_offset, src, size)

    def copy_from(dst, src, size, *, worker_id, src_offset=0):
        ctypes.memmove(dst, src + src_offset, size)

    def run(program, *, config):
        owner = device_inputs[0]
        cache = device_cache.flatten()
        for index, row in enumerate(owner["logit_rows"][:slots].tolist()):
            if row >= 0:
                device_logits[index, 0] = owner["position_ids"][0, row]
                device_logits[index, 1] = owner["embedding"][row, 0]
                device_logits[index, 2] = cache[owner["window_indices"][0, row, 0]]
        destinations = owner["window_slots"][0]
        active = destinations >= 0
        cache[destinations[active]] = owner["embedding"][active, 0]

    def embed(ids):
        return ids[:, None].expand(-1, c.FLASH.hidden_size).to(torch.bfloat16)

    graphs = SimpleNamespace(
        host_io={"idle_inputs": (inputs, {}), "logits": torch.empty(1, 3), **staging},
        host_cache=[{"window_cache": initial_cache}] + [{} for _ in range(c.TP_SIZE - 1)], ranks=[ranks],
        runtime=SimpleNamespace(copy_to=copy_to, copy_from=copy_from, run=run),
        weights=SimpleNamespace(lookup_rows=embed),
        engram=SimpleNamespace(lookup=lambda ids, n, offset, **kw: torch.zeros(2, n, ENGRAM_K), history={}),
        programs=("prefill",), arguments=({},), names=((),), config=None,
    )
    session = PackedSession(graphs, slots, context, (capacity, 16))
    a = session.admit("a", 0, capacity + 1)
    b = session.admit("b", 0, 2 if finish_b else 3)
    assert session.advance_batch("prefill", [(a, [11] * capacity)]) == {}
    with pytest.raises(ValueError, match="completed Prefill"):
        session.advance_batch("decode", [(a, [99])])
    completed = session.advance_batch("prefill", [(a, [33]), (b, [22, 23])])
    assert list(completed) == ([a, b] if finish_b else [a])
    assert completed[a].tolist() == [capacity, 33, 11]
    if finish_b:
        assert completed[b].tolist() == [1, 23, 0]
    session.release(a)
    replacement = session.admit("a", 0, 1)
    with pytest.raises(ValueError, match="Expired"):
        session.advance_batch("decode", [(a, [1])])
    queries = [(replacement, [44])]
    if not finish_b:
        queries.append((b, [24]))
    completed = session.advance_batch("prefill", queries)
    assert completed[replacement].tolist() == [0, 44, 0]
    if not finish_b:
        assert completed[b].tolist() == [2, 24, 22]


def _make_verify_target():
    shape = (4, c.BLOCK_SIZE, 1, 1)
    initial = {name: torch.zeros((sources, *shape), dtype=torch.uint8)
               for name, sources in (
                   ("window_cache", 2), ("window_scales", 2),
                   ("compressed_cache", 4), ("compressed_scales", 4),
                   ("index_cache", 4), ("index_scales", 4),
               )}
    initial["state_cache"] = torch.zeros((3, 2, 4, 2), dtype=torch.float32)
    device = [{name: value.clone() for name, value in initial.items()} for _ in range(c.EP_SIZE)]
    ranks = [{name: SimpleNamespace(data_ptr=value.data_ptr()) for name, value in banks.items()}
             for banks in device]
    def copy_from(dst, src, n, *, src_offset, worker_id):
        ctypes.memmove(dst, src + src_offset, n)

    def copy_to(dst, src, n, *, dst_offset, worker_id):
        ctypes.memmove(dst + dst_offset, src, n)

    history = {}
    g = SimpleNamespace(host_cache=[initial] * c.EP_SIZE, ranks=[ranks],
                        runtime=SimpleNamespace(copy_from=copy_from, copy_to=copy_to),
                        engram=SimpleNamespace(history=history))
    session = PackedSession(g, 2, 256, (128, 16))
    calls = []

    def dispatch(groups, index, capacity, *, sample_all=False, sample=True):
        calls.append((sample_all, sample, [(record.handle.request_id, tuple(ids))
                                           for group in groups for record, ids in group]))
        result = {}
        for group in groups:
            for rec, ids in group:
                start, end = rec.committed, rec.committed + len(ids)
                rec.pages[:] = list(range(rec.handle.slot * 2, rec.handle.slot * 2 + (end + 127) // 128))
                history[rec.handle] = (*history.get(rec.handle, ())[:start], *ids)
                for rank in range(rec.handle.dp * c.TP_SIZE, (rec.handle.dp + 1) * c.TP_SIZE):
                    for name, region in cache_regions(device[rank], start=start, end=end,
                                                      base=rec.handle.slot * 2, slot=rec.handle.slot):
                        region.fill_(end % 255)
                if sample_all:
                    result[rec.handle] = [t + 1 for t in ids]
        return result

    session._dispatch = dispatch
    return session, device, calls


@pytest.mark.parametrize("candidates,accepted", [((44, 45, 46, 47), 0), ((11, 12, 16, 17), 2),
                                                  ((11, 12, 13, 14), 4)])
def test_rejection_restores_pages_engram_and_ring(candidates, accepted):
    session, device, calls = _make_verify_target()
    first = session.admit("first", 0, 127)
    other = session.admit("other", 0, 127)
    session.advance_batch("prefill", [(first, [1] * 127)])
    session.advance_batch("prefill", [(other, [2] * 127)])
    expected, baseline, _ = _make_verify_target()
    control = expected.admit("first", 0, 127)
    sibling = expected.admit("other", 0, 127)
    expected.advance_batch("prefill", [(control, [1] * 127)])
    expected.advance_batch("prefill", [(sibling, [2] * 127)])
    expected._advance(expected._group_queries(
        1, [(control, (10, *candidates[:accepted])), (sibling, (30, 31))], verify=True,
    )[1], 1, sample=False)
    replies = session.verify_batch([(first, 10, candidates), (other, 30, (31,))])
    assert replies[first].tokens == (*candidates[:accepted], 11 + accepted)
    assert replies[first].accepted == accepted
    assert replies[other].tokens == (31, 32)
    assert session._lookup(first).committed == 128 + accepted
    assert session._lookup(other).committed == 129
    assert session.graphs.engram.history[first] == (*([1] * 127), 10, *candidates[:accepted])
    assert all(torch.equal(value, baseline[rank][name])
               for rank, banks in enumerate(device) for name, value in banks.items())
    if accepted != len(candidates):
        assert calls[-1] == (False, False, [("first", (10, *candidates[:accepted]))])


def test_validation_is_non_mutating():
    session, _, calls = _make_verify_target()
    handle = session.admit("pending", 3, 2)
    with pytest.raises(ValueError, match="completed Prefill"):
        session.verify_batch([(handle, 1, (2,))])
    assert not session.failed and not calls
    session.advance_batch("prefill", [(handle, (3, 4))])
    with pytest.raises(ValueError, match="artifact token capacity"):
        session.verify_batch([(handle, 4, tuple(range(16)))])
    assert not session.failed and session._lookup(handle).committed == 2


def test_verify_checks_device_sample_against_finite_logits():
    session, _, _ = _make_verify_target()
    handle = session.admit("pending", 0, 2)
    ids = torch.zeros((c.MAX_LOGIT_ROWS, c.SAMPLED_IDS_PAD), dtype=torch.int32)
    logits = torch.zeros((c.MAX_LOGIT_ROWS, c.FLASH.vocab_size), dtype=torch.float32)
    ids[:2, 0] = torch.tensor([8, 3])
    logits[0, 8] = logits[1, 3] = 1
    session.graphs.ranks.append([{
        "sampled_ids": SimpleNamespace(data_ptr=ids.data_ptr()),
        "logits": SimpleNamespace(data_ptr=logits.data_ptr()),
    }])
    def copy_from(dst, src, size, *, worker_id, src_offset=0):
        ctypes.memmove(dst, src + src_offset, size)

    session.graphs.runtime.copy_from = copy_from
    rows = [(handle, 0, 0), (handle, 0, 1)]
    assert session._verification_ids(rows) == {handle: [8, 3]}
    logits[0, 9] = 2
    with pytest.raises(RuntimeError, match="vocabulary argmax"):
        session._verification_ids(rows)
    logits[1, 7] = float("nan")
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        session._verification_ids(rows)
