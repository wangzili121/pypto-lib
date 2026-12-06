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
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from models.deepseek_v4_1_flash_a3 import config as c
from models.deepseek_v4_1_flash_a3.host import prepare_prefill_inputs
from models.deepseek_v4_1_flash_a3.packed import PackedSession
from models.deepseek_v4_1_flash_a3.weights import ENGRAM_K


@pytest.mark.parametrize("finish_b", [True, False])
@pytest.mark.parametrize("greedy_ids", [True, False])
@pytest.mark.parametrize("reuse_upload_pool", [True, False])
def test_packed_prefill_returns_completed_requests_and_expires_released_handles(
    finish_b, greedy_ids, reuse_upload_pool, request,
):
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
    device_ids = torch.zeros(c.MAX_LOGIT_ROWS, c.SAMPLED_IDS_PAD, dtype=torch.int32)
    transfers = []
    initial_cache = torch.zeros(1, slots * context // capacity, capacity, dtype=torch.bfloat16)
    device_cache = initial_cache.clone()
    ranks = [{name: SimpleNamespace(data_ptr=field.data_ptr()) for name, field in image.items()}
             for image in device_inputs]
    ranks[0]["logits"] = SimpleNamespace(data_ptr=device_logits.data_ptr())
    ranks[0]["sampled_ids"] = SimpleNamespace(data_ptr=device_ids.data_ptr())
    ranks[0]["window_cache"] = SimpleNamespace(data_ptr=device_cache.data_ptr())

    def copy_to(dst, src, size, *, worker_id, dst_offset=0):
        ctypes.memmove(dst + dst_offset, src, size)

    def copy_from(dst, src, size, *, worker_id, src_offset=0):
        transfers.append(size)
        ctypes.memmove(dst, src + src_offset, size)

    def run(program, *, config):
        owner = device_inputs[0]
        cache = device_cache.flatten()
        for index, row in enumerate(owner["logit_rows"][:slots].tolist()):
            if row >= 0:
                device_logits[index, 0] = owner["position_ids"][0, row]
                device_logits[index, 1] = owner["embedding"][row, 0]
                device_logits[index, 2] = cache[owner["window_indices"][0, row, 0]]
                device_ids[index, 0] = device_logits[index].argmax()
                device_ids[index, c.SAMPLED_FINITE_COLUMN] = 1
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
    uploads = ThreadPoolExecutor(max_workers=c.TP_SIZE) if reuse_upload_pool else None
    if uploads is not None:
        request.addfinalizer(uploads.shutdown)
    session = PackedSession(graphs, slots, context, (capacity, 16), upload_workers=uploads)
    a = session.admit("a", 0, capacity + 1)
    b = session.admit("b", 0, 2 if finish_b else 3)
    assert session.advance_batch("prefill", [(a, [11] * capacity)]) == {}
    with pytest.raises(ValueError, match="completed Prefill"):
        session.advance_batch("decode", [(a, [99])])
    completed = session.advance_batch("prefill", [(a, [33]), (b, [22, 23])], greedy_ids=greedy_ids)
    assert list(completed) == ([a, b] if finish_b else [a])
    if greedy_ids:
        assert transfers == [len(completed) * c.SAMPLED_IDS_PAD * 4]
        assert completed[a] == 0
        if finish_b:
            assert completed[b] == 1
    else:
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


def test_release_coalesces_owned_pages_and_preserves_neighbor_slots():
    first_dp = c.TP_SIZE
    calls = []
    initial = {
        "window_cache": torch.zeros((3, 9, 8), dtype=torch.uint8),
        "state_cache": torch.zeros((2, 2, 8), dtype=torch.uint8),
    }
    active = {name: torch.ones_like(value) for name, value in initial.items()}
    ranks = [{} for _ in range(c.EP_SIZE)]
    ranks[first_dp] = {name: SimpleNamespace(data_ptr=value.data_ptr()) for name, value in active.items()}
    host_cache = [{} for _ in ranks]
    host_cache[first_dp] = initial

    def copy_to(dst, src, size, *, worker_id, dst_offset):
        calls.append((worker_id, size))
        ctypes.memmove(dst + dst_offset, src, size)

    graphs = SimpleNamespace(host_cache=host_cache, ranks=[ranks], host_io={}, engram=SimpleNamespace(history={}),
                             runtime=SimpleNamespace(copy_to=copy_to))
    session = PackedSession(graphs, 2, 512, (128, 16))
    other = session.admit("other", 1, 2)
    handle = session.admit("released", 1, 2)
    record = session._lookup(handle)
    record.pages.extend((4, 5, 6))
    record.committed = 129
    session.release(handle)
    assert calls == [(first_dp, 24)] * 3 + [(first_dp, 8)] * 2
    expected = torch.ones_like(active["window_cache"])
    expected[:, 4:7].zero_()
    assert torch.equal(active["window_cache"], expected)
    assert torch.equal(active["state_cache"][:, 0], torch.ones_like(active["state_cache"][:, 0]))
    assert not active["state_cache"][:, 1].any()
    assert session._lookup(other).handle is other
    assert session.admit("next", 1, 2).slot == handle.slot


def _make_verify_target():
    history = {}
    graphs = SimpleNamespace(engram=SimpleNamespace(history=history), runtime=SimpleNamespace(), ranks=[], host_io={})
    session = PackedSession(graphs, 2, 384, (128, 16))
    calls = []

    def dispatch(groups, index, capacity, *, sample_all=False, greedy_ids=False):
        calls.append((sample_all, [(rec.handle.request_id, tuple(ids))
                                   for group in groups for rec, ids in group]))
        predictions = {}
        for group in groups:
            for rec, ids in group:
                start = rec.committed
                end = start + len(ids)
                needed = (end + c.BLOCK_SIZE - 1) // c.BLOCK_SIZE
                base = rec.handle.slot * session._pages_per_slot
                rec.pages.extend(range(base + len(rec.pages), base + needed))
                history[rec.handle] = (*history.get(rec.handle, ())[:start], *ids)
                if sample_all:
                    predictions[rec.handle] = [token + 1 for token in ids]
        return predictions

    session._dispatch = dispatch
    return session, calls


@pytest.mark.parametrize("candidates,accepted", [((44, 45, 46, 47), 0), ((11, 12, 16, 17), 2),
                                                  ((11, 12, 13, 14), 4)])
@pytest.mark.parametrize("direct", [False, True])
def test_verify_commits_visible_prefix_without_replay(candidates, accepted, direct):
    session, calls = _make_verify_target()
    first = session.admit("first", 0, 127)
    other = session.admit("other", 0, 127)
    session.advance_batch("prefill", [(first, [1] * 127)])
    session.advance_batch("prefill", [(other, [2] * 127)])
    copies = []
    def read_teacher(rank, first_row, count, *, out=None):
        copies.append((rank, first_row, count))
        value = torch.arange(first_row, first_row + count).unsqueeze(1)
        return value if out is None else out.copy_(value)

    session._read_logits = read_teacher
    first_buffer = torch.empty(5, 1)
    other_buffer = torch.empty(1, 1)
    teacher = {first: first_buffer, other: other_buffer} if direct else {first: None, other: 1}
    replies = session.verify_batch([(first, 10, candidates), (other, 30, (31,))], teacher=teacher)
    assert replies[first].tokens == (*candidates[:accepted], 11 + accepted)
    assert replies[other].tokens == (31, 32)
    assert session._lookup(first).committed == 128 + accepted
    assert session._lookup(other).committed == 129
    assert session.graphs.engram.history[first] == (*([1] * 127), 10, *candidates[:accepted])
    assert calls[2:] == [(True, [("first", (10, *candidates)), ("other", (30, 31))])]
    assert copies == [(0, 0, accepted + 1), (0, 5, 1)]
    assert teacher[other][:, 0].tolist() == [5]
    assert teacher[first][:, 0].tolist() == list(range(accepted + 1))
    if direct:
        assert teacher[first].data_ptr() == first_buffer.data_ptr()
        assert teacher[other].data_ptr() == other_buffer.data_ptr()
    # A still-owned second page can have no committed rows yet. The next
    # Verify then starts at the correction token and overwrites rejected data.
    assert session._lookup(first).pages == [0, 1]
    before = session._lookup(first).committed
    next_reply = session.verify_batch([(first, replies[first].tokens[-1], (77,))])[first]
    assert next_reply.tokens == (12 + accepted,)
    assert session._lookup(first).committed == before + 1
    assert len(session.graphs.engram.history[first]) == before + 1


def test_validation_is_non_mutating():
    session, calls = _make_verify_target()
    handle = session.admit("pending", 3, 2)
    with pytest.raises(ValueError, match="completed Prefill"):
        session.verify_batch([(handle, 1, (2,))])
    assert not session.failed and not calls
    session.advance_batch("prefill", [(handle, (3, 4))])
    with pytest.raises(ValueError, match="artifact token capacity"):
        session.verify_batch([(handle, 4, tuple(range(16)))])
    assert not session.failed and session._lookup(handle).committed == 2


def test_draft_batches_distinct_owners_and_clears_departing_group(request):
    from models.deepseek_v4_1_flash_a3.orthrus_draft.resident import ResidentDraft

    target, _ = _make_verify_target()
    first = target.admit("a", 0, 2)
    other = target.admit("b", 2, 2)
    for handle in (first, other):
        target._lookup(handle).committed = 2

    draft = ResidentDraft.__new__(ResidentDraft)
    draft.geometry = SimpleNamespace(block=8, context=128)
    draft.last_layers = 0
    draft.program = object()
    draft.arguments = []
    draft.previous_owners = set()
    draft.counts = torch.zeros(c.EP_SIZE, dtype=torch.int32)
    draft.sampled = torch.empty((c.MAX_LOGIT_ROWS, c.SAMPLED_IDS_PAD), dtype=torch.int32)
    output = torch.zeros((c.EP_SIZE, c.MAX_LOGIT_ROWS, c.SAMPLED_IDS_PAD), dtype=torch.int32)
    draft.ranks = [{"sampled_ids": SimpleNamespace(data_ptr=row.data_ptr())} for row in output]
    calls = []
    staged = []
    uploads = []

    def stage(handle, position, pages, anchor, count):
        staged.append((handle.dp, anchor, count))

    def run(program, execute, *, config):
        assert program is draft.program and execute == 1
        calls.append(draft.counts.tolist())
        for dp, anchor, count in staged:
            output[dp * c.TP_SIZE, :count, 0] = anchor + torch.arange(count) + 1
            output[dp * c.TP_SIZE, :count, c.SAMPLED_FINITE_COLUMN] = 1
        staged.clear()

    draft._stage = stage
    draft.inputs = SimpleNamespace(upload=lambda _, rank, owner: uploads.append((rank, owner)))
    draft.graphs = SimpleNamespace(
        runtime=SimpleNamespace(run=run, copy_from=lambda dst, src, n, **_: ctypes.memmove(dst, src, n)),
        config=None,
    )
    draft.runtime = draft.graphs.runtime
    draft.upload_workers = ThreadPoolExecutor(max_workers=c.TP_SIZE)
    request.addfinalizer(draft.upload_workers.shutdown)
    assert draft.propose_batch(target, [(first, 7, 3), (other, 23, 1)]) == {first: [8, 9, 10], other: [24]}
    assert len(calls) == 1 and calls[0][::c.TP_SIZE] == [8, 0, 8, 0]
    uploads.clear()
    assert draft.propose(target, other, 9, 2) == [10, 11]
    assert calls[1][::c.TP_SIZE] == [0, 0, 8, 0]
    assert set(uploads) == {(rank, other.dp * c.TP_SIZE) for rank in (*range(4), *range(8, 12))}
    duplicate = target.admit("c", 2, 2)
    with pytest.raises(ValueError, match="one request per DP"):
        draft.propose_batch(target, [(other, 9, 2), (duplicate, 19, 1)])
    assert len(calls) == 2


def test_draft_capture_uploads_the_owner_image_only_to_the_capture_bank():
    from models.deepseek_v4_1_flash_a3.orthrus_draft.resident import ResidentDraft
    from models.deepseek_v4_1_flash_a3.replay import DecodeInputs

    inputs = DecodeInputs({"logit_row_indices": torch.full((16,), -1, dtype=torch.int32)})
    inputs.fields[2]["logit_row_indices"][:7] = torch.arange(7, dtype=torch.int32)
    owner = 2 * c.TP_SIZE
    peers = range(owner, owner + c.TP_SIZE)
    banks = {rank: torch.full_like(inputs.images[0], 255) for rank in peers}
    capture = torch.full_like(inputs.images[0], 127)
    inputs.devices.update({rank: SimpleNamespace(data_ptr=row.data_ptr()) for rank, row in banks.items()})
    draft = ResidentDraft.__new__(ResidentDraft)
    draft.inputs = inputs
    draft.capture_inputs = SimpleNamespace(devices={owner: SimpleNamespace(data_ptr=capture.data_ptr())})
    draft.runtime = SimpleNamespace(copy_to=lambda dst, src, size, **_: ctypes.memmove(dst, src, size))
    with ThreadPoolExecutor(max_workers=c.TP_SIZE) as draft.upload_workers:
        draft._upload_ranks(peers, owner, capture_owner=True)
        assert torch.equal(capture, inputs.images[2])
        assert bool((banks[owner] == 255).all())
        for rank in range(owner + 1, owner + c.TP_SIZE):
            assert torch.equal(banks[rank], inputs.images[1])
        inputs.fields[2]["logit_row_indices"][0] = 5
        draft._upload_ranks(peers, owner)
        assert torch.equal(banks[owner], inputs.images[2])
        assert not torch.equal(capture, inputs.images[2])


def test_draft_capture_is_exposed_after_finite_sampled_rows():
    from models.deepseek_v4_1_flash_a3.orthrus_draft.resident import FinalState, ResidentDraft, _CaptureBinding

    target, _ = _make_verify_target()
    handle = target.admit("capture", 2, 2)
    record = target._lookup(handle)
    record.committed = 7
    record.pages = [0]
    owner = handle.dp * c.TP_SIZE
    draft = ResidentDraft.__new__(ResidentDraft)
    draft.geometry = SimpleNamespace(block=16, context=128)
    draft.last_layers = 1
    draft.program = object()
    draft.arguments = (object(), -1)
    draft.student = None
    draft.previous_owners = set()
    draft.counts = torch.zeros(c.EP_SIZE, dtype=torch.int32)
    sampled = torch.zeros((c.MAX_LOGIT_ROWS, c.SAMPLED_IDS_PAD), dtype=torch.int32)
    sampled[:7, 0] = torch.arange(7)
    sampled[:3, c.SAMPLED_FINITE_COLUMN] = 1
    draft.sampled = torch.empty_like(sampled)
    draft.ranks = [{"sampled_ids": SimpleNamespace(data_ptr=sampled.data_ptr())} for _ in range(c.EP_SIZE)]
    binding = _CaptureBinding((object(), owner), object(), FinalState(object(), object()), {owner: {}})
    draft._capture_bindings = {owner: binding}
    draft._stage = lambda *_: None
    draft._upload_ranks = lambda *_, **__: None
    dispatches = []

    def run(program, *args, config):
        assert program is draft.program and args[-1] == 1
        dispatches.append(args[:-1])

    draft.graphs = SimpleNamespace(
        runtime=SimpleNamespace(run=run, copy_from=lambda dst, src, n, **_: ctypes.memmove(dst, src, n)),
        config=None,
    )
    with pytest.raises(FloatingPointError, match="Nonfinite Orthrus draft logits"):
        draft.propose(target, handle, 1, 3, capture_rows=7)
    assert draft.student is None

    sampled[:7, c.SAMPLED_FINITE_COLUMN] = 1
    assert draft.propose(target, handle, 1, 3, capture_rows=7) == [0, 1, 2]
    capture = draft.student
    assert capture.position == 7 and capture.pages == (0,) and capture.rows == 7
    assert capture.logits is binding.logits and capture.final_state is binding.final_state
    assert capture.ffn_tape is binding.tape
    draft.propose(target, handle, 2, 3)
    assert draft.student is capture
    assert dispatches == [binding.arguments, binding.arguments, draft.arguments]


@pytest.mark.parametrize("tp", (1, 4))
def test_online_adam_batches_diagnostics_before_publishing(monkeypatch, tp):
    import pypto.runtime
    from models.deepseek_v4_1_flash_a3.orthrus_draft.online.adam import PackedAdam, packed_parameters

    def tensor(ptr, shape, dtype, *, buffer, byte_offset=0):
        return SimpleNamespace(data_ptr=ptr, shape=tuple(shape), dtype=dtype, buffer=buffer, byte_offset=byte_offset)

    def stack(shards, shape, workers):
        return SimpleNamespace(shards=tuple(shards), full_shape=tuple(shape), worker_ids=tuple(workers))

    monkeypatch.setattr(pypto.runtime, "DeviceTensor", tensor)
    monkeypatch.setattr(pypto.runtime, "StackedDeviceTensor", stack)

    def allocate(shape, dtype, *, worker_id):
        value = torch.empty(shape, dtype=dtype)
        return tensor(value.data_ptr(), shape, dtype, buffer=value)

    copies, operations = [], []
    invalid = False
    zero = True
    parameter_index = 0

    def run(program, *args, config):
        nonlocal parameter_index
        operations.append(program)
        if program == "stage":
            sums, flags = args[2:4]
            parameter_index += 1
            for lane, (subtotal, finite) in enumerate(zip(sums.shards, flags.shards, strict=True)):
                total = 0. if zero else 2.0 ** (-parameter_index - lane)
                norm = torch.tensor([[total] + [0.] * 7], dtype=torch.float32)
                valid = torch.ones_like(norm)
                if invalid and parameter_index == 3:
                    valid[0, 0] = 0
                ctypes.memmove(subtotal.data_ptr, norm.data_ptr(), norm.nbytes)
                ctypes.memmove(finite.data_ptr, valid.data_ptr(), valid.nbytes)

    def read_stacked(bank, host):
        operations.append("read")
        for out, device, rank in zip(host, bank.shards, bank.worker_ids, strict=True):
            ctypes.memmove(out.data_ptr(), device.data_ptr, out.nbytes)
            copies.append(rank)

    model = SimpleNamespace(hidden_size=128, q_lora_rank=64, head_dim=64, num_attention_heads=tp * 8,
                            o_groups=tp * 2, o_lora_rank=32, num_hidden_layers=2)
    items = packed_parameters(model, tp)
    runtime = SimpleNamespace(alloc_tensor=allocate, run=run, copy_stacked_from=read_stacked)
    banks = [{p.name: allocate((2, *p.shape), torch.float32 if p.fp32 else torch.bfloat16, worker_id=rank) for p in items}
             for rank in range(tp)]
    optimizer = PackedAdam(SimpleNamespace(runtime=runtime, config=None, tp=tp, world=tp, ranks=banks, last_layers=2),
                           model, {p.program_key: ("stage", "initialize", "apply-publish") for p in items})
    gradients = {p.name: stack([banks[lane][p.name] for lane in range(1 if p.replicated else tp)], (), ())
                 for p in items}

    def differentiate(consume):
        for layer in (1, 0):
            consume(SimpleNamespace(layer=layer, owner=0, parameter_gradients=gradients))
        return SimpleNamespace(rows=7, value=0.1)

    skipped = optimizer.update(differentiate, rate=0.001)
    assert not skipped.applied and skipped.version == 0 and skipped.gradient_norm == 0.
    assert copies == list(range(tp))
    assert operations[operations.index("read") + 1:] == []
    operations.clear()
    copies.clear()
    parameter_index = 0
    zero = False

    first = optimizer.update(differentiate, rate=0.001)
    terms = [2.0 ** (-index - lane) for index, p in enumerate(items * 2, 1)
             for lane in range(1 if p.replicated else tp)]
    assert first.applied and first.version == 1 and first.gradient_norm == sum(terms) ** .5
    assert copies == list(range(tp))
    assert operations[operations.index("read") + 1:] == ["apply-publish"] * 14

    operations.clear()
    copies.clear()
    parameter_index = 0
    invalid = True
    failed = optimizer.update(differentiate, rate=0.001)
    assert not failed.applied and failed.version == 1 and failed.gradient_norm is None
    assert copies == list(range(tp))
    assert operations == ["stage"] * 14 + ["read"]


@pytest.mark.parametrize("last_layers", (1, 2, 4))
def test_online_backward_stops_at_the_frozen_prefix(last_layers):
    from models.deepseek_v4_1_flash_a3.orthrus_draft.online.learner import ResidentLearner

    learner = ResidentLearner.__new__(ResidentLearner)
    learner.draft = SimpleNamespace(student=object(), last_layers=last_layers)
    learner.loss = lambda student, teacher: teacher
    learner.lm_head = lambda loss: loss
    learner.final = lambda student, value: value
    learner.ffn_post = lambda student, boundary, *, layer: layer
    learner.dispatch = lambda student, post: post
    learner.experts = lambda packets: packets
    learner.ffn_input = lambda student, packets, expert: expert
    learner.ffn_mhc = lambda student, post, collapsed: collapsed
    layer_output, parameter_gradient, propagated = [], [], []

    def attention_post(student, layer, *, propagate_input):
        layer_output.append((layer, propagate_input))
        return layer

    def step(differentiate, *, rate):
        assert rate == 1e-5
        return differentiate(parameter_gradient.append)

    learner.attention_post = attention_post
    learner.wo = learner.attention = lambda student, layer: layer
    learner.qkv = lambda student, layer: layer
    learner.attention_input = lambda student, layer: propagated.append(layer)
    learner.optimizer = SimpleNamespace(update=step)

    teacher = object()
    assert learner.update(teacher, rate=1e-5) is teacher
    layers = list(range(c.FLASH.num_hidden_layers - 1, c.FLASH.num_hidden_layers - last_layers - 1, -1))
    assert parameter_gradient == layers
    assert propagated == layers[:-1]
    assert layer_output == [(layer, layer != layers[-1]) for layer in layers]
    assert learner.draft.student is None



def test_attention_vjp_uploads_fresh_controls_once_per_active_rank(monkeypatch):
    import pypto.runtime
    from models.deepseek_v4_1_flash_a3.orthrus_draft.attention_history import packed_swa_controls
    from models.deepseek_v4_1_flash_a3.orthrus_draft.online.attention_vjp import PackedAttentionVJP

    def tensor(ptr, shape, dtype, *, buffer, byte_offset=0):
        return SimpleNamespace(data_ptr=ptr, shape=tuple(shape), dtype=dtype, buffer=buffer,
                               byte_offset=byte_offset, nbytes=buffer.nbytes)

    def allocate(shape, dtype, *, worker_id, init=None):
        value = torch.empty(shape, dtype=dtype) if init is None else init.clone()
        return tensor(value.data_ptr(), shape, dtype, buffer=value)

    copies = []

    def copy_to(dst, src, size, *, worker_id):
        copies.append(worker_id)
        ctypes.memmove(dst, src, size)

    def run(program, *args, config):
        for bound, expected in zip(args[9:12], controls, strict=True):
            for shard in bound.shards[owner:owner + tp]:
                observed = torch.empty_like(expected)
                ctypes.memmove(observed.data_ptr(), shard.data_ptr, observed.nbytes)
                assert torch.equal(observed, expected)

    monkeypatch.setattr(pypto.runtime, "DeviceTensor", tensor)
    monkeypatch.setattr(pypto.runtime, "StackedDeviceTensor",
                        lambda shards, shape, workers: SimpleNamespace(shards=tuple(shards)))
    tp, pages = c.TP_SIZE, 4
    runtime = SimpleNamespace(alloc_tensor=allocate, copy_to=copy_to, run=run)
    unused = SimpleNamespace(shape=(1,))
    banks = [{"window_lookup": unused, "compressed_lookup": unused, "draft_sink": unused}] * (2 * tp)
    proposer = SimpleNamespace(runtime=runtime, config=None, ranks=banks, world=len(banks), block=16,
                               tp=tp, pages=pages, last_layers=2)
    vjp = PackedAttentionVJP(proposer, "vjp", SimpleNamespace(num_hidden_layers=40))
    monkeypatch.setattr(vjp, "_cache", lambda *_: None)
    monkeypatch.setattr(vjp, "_view", lambda *_: unused)
    for owner, position, expected_uploads in ((tp, 255, list(range(tp, 2 * tp))), (tp, 255, []),
                                              (0, 129, list(range(tp))), (tp, 255, list(range(tp, 2 * tp)))):
        student = SimpleNamespace(owner=owner, position=position, pages=(2, 0),
                                  ffn_tape=dict.fromkeys(range(len(banks)), dict.fromkeys(vjp.tape_shapes)))
        seed = SimpleNamespace(owner=owner, layer=39, rows=7, context=None, residual=None,
                               parameter_gradients=None)
        rows, starts, _, bias = packed_swa_controls(student.pages, position, pages)
        controls = rows, starts, bias
        copies.clear()
        vjp(student, seed)
        assert copies == expected_uploads


def test_expert_reverse_reuses_weight_views_across_owners(monkeypatch):
    import sys
    from math import prod

    from models.deepseek_v4_1_flash_a3.orthrus_draft.online.expert_reverse import PackedExpertReverse

    def tensor(ptr, shape, dtype, *, buffer, byte_offset=0):
        return SimpleNamespace(data_ptr=ptr, shape=shape, dtype=dtype, buffer=buffer, byte_offset=byte_offset)

    stub = SimpleNamespace(
        DeviceTensor=tensor, StackedDeviceTensor=lambda shards, shape, ranks: SimpleNamespace(
            shards=tuple(shards), full_shape=shape, worker_ids=ranks,
        ),
    )
    monkeypatch.setitem(sys.modules, "pypto.runtime", stub)

    def allocate(shape, dtype, *, worker_id):
        return tensor(worker_id + 1, shape, dtype, buffer=object())

    launches = []
    runtime = SimpleNamespace(alloc_tensor=allocate, run=lambda _, *args, config: launches.append(args))
    banks = []
    names = ("routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale", "routed_w2", "routed_w2_scale")
    for rank in range(8):
        banks.append({name: tensor(4096 * (rank + 1) + 64, (), torch.float32 if name.endswith("_scale") else torch.int8,
                                   buffer=object(), byte_offset=64) for name in names})
    reverse = PackedExpertReverse(runtime, None, "reverse", banks, 16, 128, 64, 6, 2, 4)
    for layer, owner in ((39, 0), (38, 4), (39, 4)):
        packets = SimpleNamespace(layer=layer, owner=owner, metadata=None, input=None, gradient=None, weights=None,
                                  rows=7, epoch=3)
        result = reverse(packets)
        assert result.owner == owner and result.layer == layer

    for args, layer in zip(launches, (39, 38, 39), strict=True):
        for packed, shape, name in zip(args[4:10], reverse.shape, names, strict=True):
            assert packed.full_shape == (8, *shape) and packed.worker_ids == tuple(range(8))
            for view, bank in zip(packed.shards, banks, strict=True):
                allocation = bank[name]
                offset = layer * prod(shape) * allocation.dtype.itemsize
                assert view.data_ptr == allocation.data_ptr + offset
                assert view.byte_offset == allocation.byte_offset + offset
                assert view.buffer is allocation.buffer and view.dtype == allocation.dtype
    assert all(a is b for a, b in zip(launches[0][4:10], launches[2][4:10], strict=True))
    assert [args[-1] for args in launches] == [1, 1, 2]



def test_ffn_input_vjp_reuses_weights_but_uses_the_current_capture(monkeypatch):
    import sys

    from models.deepseek_v4_1_flash_a3.orthrus_draft.online.ffn_input_vjp import PackedFFNInputVJP

    def tensor(ptr, shape, dtype, *, buffer, byte_offset=0):
        return SimpleNamespace(data_ptr=ptr, shape=shape, dtype=dtype, buffer=buffer, byte_offset=byte_offset)

    monkeypatch.setitem(sys.modules, "pypto.runtime", SimpleNamespace(
        DeviceTensor=tensor, StackedDeviceTensor=lambda shards, shape, ranks: SimpleNamespace(
            shards=tuple(shards), full_shape=shape, worker_ids=ranks,
        ),
    ))
    runtime = SimpleNamespace(alloc_tensor=lambda shape, dtype, worker_id: tensor(
        worker_id, shape, dtype, buffer=object(),
    ))
    launches = []
    runtime.run = lambda graph, *args, config: launches.append(args)
    names = ("shared_w13", "shared_w1_scale", "shared_w3_scale", "shared_w2", "shared_w2_scale",
             "gate_weight", "ffn_norm_weight")
    tapes = ("ffn_tape_vectors", "ffn_tape_route_ids")
    ranks = 8
    banks = [{name: tensor(rank * 4096, (1,), torch.float32, buffer=object(), byte_offset=128)
              for name in names} for rank in range(ranks)]
    ordinary = [{name: tensor(rank, (1,), torch.float32, buffer=object())
                 for name in tapes} for rank in range(ranks)]
    proposer = SimpleNamespace(runtime=runtime, config=None, world=ranks, tp=4, last_layers=2,
                               block=16, ranks=ordinary)
    model = SimpleNamespace(num_hidden_layers=40, hidden_size=128, moe_intermediate_size=64, n_routed_experts=8)
    actor = PackedFFNInputVJP(proposer, "ffn-input", banks, model)

    for layer, owner in ((39, 0), (38, 4), (39, 4)):
        capture = {name: tensor(100 + owner, (1,), torch.float32, buffer=object()) for name in tapes}
        student = SimpleNamespace(ffn_tape={owner: capture})
        seed = SimpleNamespace(layer=layer, owner=owner, rows=7, input=None, route=None)
        assert actor(student, SimpleNamespace(local_gradient=None), seed).layer == layer
        for live, name in zip(launches[-1][:2], tapes, strict=True):
            assert live.shards[owner] is capture[name]
            peer = 4 if owner == 0 else 0
            assert live.shards[peer] is ordinary[peer][name]

    for first, other_layer, last in zip(*(args[5:12] for args in launches), strict=True):
        assert first is last and other_layer is not first
        for item, previous in zip(first.shards, other_layer.shards, strict=True):
            layer_bytes = torch.Size(item.shape).numel() * item.dtype.itemsize
            assert item.byte_offset == previous.byte_offset + layer_bytes
            assert item.data_ptr == previous.data_ptr + layer_bytes
            assert item.buffer is previous.buffer



def test_decode_excludes_touched_pages_beyond_visible_prefix():
    session, _ = _make_verify_target()
    handle = session.admit("boundary", 0, 253)
    session.advance_batch("prefill", [(handle, [1] * 128)])
    session.advance_batch("prefill", [(handle, [1] * 125)])
    session.verify_batch([(handle, 1, (40,) * 7)])
    record = session._lookup(handle)
    assert record.committed == 254 and record.pages == [0, 1, 2]
    stage = {
        "c1a_index_block_table": torch.empty((2, 3), dtype=torch.int32),
        "c2a_index_block_table": torch.empty((2, 2), dtype=torch.int32),
        "state_block_table": torch.empty((2, 1), dtype=torch.int32),
        "engram_lookup": torch.empty((2, 16, 1), dtype=torch.bfloat16),
    }
    session.graphs.host_io = {"idle_inputs": (stage, stage)}
    session.graphs.rope_tables = (None, None)
    session.graphs.weights = SimpleNamespace(lookup_rows=lambda ids: torch.zeros((len(ids), c.FLASH.hidden_size)))
    session.graphs.engram.lookup_packed = lambda requests, cap: torch.zeros((2, cap, 1), dtype=torch.bfloat16)
    values, _, _ = session._inputs([(record, (2,))], 1, 16)
    assert values["c1a_index_block_table"][0].tolist() == [0, 1, -1]
    assert values["c2a_index_block_table"][0].tolist() == [0, -1]
    assert values["window_indices"].max().item() == 254
    assert values["c2a_compressed_slots"].max().item() == -1
    assert record.pages == [0, 1, 2]


def test_decode_cache_rows_match_paged_reference_across_window_and_pair_boundaries():
    from models.deepseek_v4_1_flash_a3.utils import paged_slots, window_metadata

    session = PackedSession(None, 2, 645, (128, 16))
    table = torch.tensor([[5, 1, 3, 4, 0, 2], [9, 10, 8, 7, 11, 6]], dtype=torch.int32)
    half = table[:, :3]
    positions = torch.tensor([0, 1, 126, 127, 128, 129, 254, 255, 256, 257, 510, 511, 512, 513, 644],
                             dtype=torch.int32)
    requests = torch.arange(len(positions), dtype=torch.int32) % len(table)
    for pos, req in ((positions, requests), (positions[:0], requests[:0])):
        slots, window, _ = window_metadata(pos, req, table)
        compressed = paged_slots(pos, req, half, c.BLOCK_SIZE, 2, True)
        results = session._decode_cache_rows(pos, req, table)
        for value, expected in zip(results, (slots, window, compressed), strict=True):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)


def test_packed_engram_preserves_independent_histories_after_rejection():
    from models.deepseek_v4_1_flash_a3.engram import HostEngram

    def read_table(name, ids):
        if name.endswith(".weight"):
            lanes = torch.arange(c.FLASH.engram_head_dim)
            return ((ids[:, None] + lanes) % 31 - 15).to(torch.int8)
        return (ids[:, None] % 7 + 1).float().expand(-1, c.FLASH.engram_head_dim // 32) / 8

    def create():
        engram = object.__new__(HostEngram)
        engram.checkpoint = SimpleNamespace(tensor_rows=read_table)
        engram.token_map = torch.arange(64)
        engram.pad_id = 0
        engram.history = {}
        columns = (c.FLASH.engram_max_ngram_size - 1) * c.FLASH.engram_n_heads
        engram.primes = torch.full((len(c.FLASH.engram_layer_ids), columns), 41)
        engram.offsets = engram.primes.cumsum(-1) - engram.primes
        engram.multipliers = torch.arange(1, 1 + 2 * c.FLASH.engram_max_ngram_size, 2).repeat(
            len(c.FLASH.engram_layer_ids), 1,
        )
        engram.hash_ids([1, 2, 3], request_id="a")
        engram.hash_ids([8, 9], request_id="b")
        return engram

    expected, actual = create(), create()
    queries = [((10, 11, 12), 3, "a"), ((10, 11), 2, "b")]
    individual = [expected.lookup(ids, len(ids), start, request_id=handle) for ids, start, handle in queries]
    rows = actual.lookup_packed(queries, 8)
    torch.testing.assert_close(rows[:, :5], torch.cat(individual, dim=1), rtol=0, atol=0)
    assert not rows[:, 5:].any()
    assert not actual.lookup_packed([], 8).any()
    for engram in (expected, actual):
        engram.history["a"] = engram.history["a"][:4]
    following = actual.lookup_packed([((15,), 4, "a")], 1)
    torch.testing.assert_close(following, expected.lookup([15], 1, 4, request_id="a"), rtol=0, atol=0)
    for handle in ("a", "b"):
        assert torch.equal(actual.history[handle], expected.history[handle])


@pytest.mark.parametrize("registered", (False, True))
def test_verify_compact_output_and_full_logits_audit(registered):
    session, _ = _make_verify_target()
    handle = session.admit("pending", 0, 2)
    ids = torch.zeros((c.MAX_LOGIT_ROWS, c.SAMPLED_IDS_PAD), dtype=torch.int32)
    if registered:
        sampled = torch.empty_like(ids).share_memory_()
        session.graphs.host_io["packed_sampled_ids"] = sampled
    logits = torch.zeros((c.MAX_LOGIT_ROWS, c.FLASH.vocab_size), dtype=torch.float32)
    ids[:2, 0] = torch.tensor([8, 3])
    ids[:2, c.SAMPLED_FINITE_COLUMN] = 1
    logits[0, 8] = logits[1, 3] = 1
    session.graphs.ranks.extend((None, [{
        "sampled_ids": SimpleNamespace(data_ptr=ids.data_ptr()),
        "logits": SimpleNamespace(data_ptr=logits.data_ptr()),
    }]))
    transfers = []

    def copy_from(dst, src, size, *, worker_id, src_offset=0):
        transfers.append(size)
        ctypes.memmove(dst, src + src_offset, size)

    session.graphs.runtime.copy_from = copy_from
    rows = [(handle, 0, 0), (handle, 0, 1)]
    assert session._read_sampled_ids(rows) == {handle: [8, 3]}
    if registered:
        assert session._sampled_output is sampled
    assert transfers == [2 * c.SAMPLED_IDS_PAD * 4]
    ids[1, c.SAMPLED_FINITE_COLUMN] = 0
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        session._read_sampled_ids(rows)
    ids[1, c.SAMPLED_FINITE_COLUMN] = 1
    session.audit_logits = True
    logits[0, 9] = 2
    with pytest.raises(RuntimeError, match="vocabulary argmax"):
        session._read_sampled_ids(rows)
    logits[1, 7] = float("nan")
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        session._read_sampled_ids(rows)


def test_teacher_readback_owns_rows_across_registered_scratch_reuse():
    session, _ = _make_verify_target()
    scratch = torch.empty((7, c.FLASH.vocab_size), dtype=torch.float32).share_memory_()
    session.graphs.host_io["logits"] = scratch
    source = torch.arange(8, dtype=torch.float32)[:, None].expand(-1, c.FLASH.vocab_size).contiguous()
    session.graphs.ranks.extend((None, [{"logits": SimpleNamespace(data_ptr=source.data_ptr())}]))

    def copy_from(dst, src, size, *, worker_id, src_offset):
        assert dst == scratch.data_ptr()
        ctypes.memmove(dst, src + src_offset, size)

    session.graphs.runtime.copy_from = copy_from
    first = session._read_logits(0, 1, 3)
    second = session._read_logits(0, 7, 1)
    assert torch.equal(first, source[1:4])
    assert torch.equal(second, source[7:8])
