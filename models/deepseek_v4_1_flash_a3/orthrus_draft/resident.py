# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind the single-host A3 draft to the resident target worker."""

from concurrent.futures import wait
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from .. import config as C
from ..device_views import resident_graph_argument
from ..driver import manifest as target_manifest
from .forward import make_packed_draft_graph
from .head import bind_head
from .history import packed_history_lookup, window_plan
from .indexer import INDEX_CAPACITIES
from .inputs import draft_engram_prefix_rows
from .packed_indexer import packed_index_prefix


@dataclass(frozen=True)
class DraftGeometry:
    block: int
    context: int
    slots: int
    last_layers: int = 0

    def __post_init__(self):
        if self.block not in (4, 8, 16, 32) or not self.block <= self.context <= INDEX_CAPACITIES[-1] or self.slots <= 0:
            raise ValueError("Invalid A3 draft geometry")
        if self.block < 16 and self.last_layers:
            raise ValueError("K4 and K8 Draft currently support frozen-head inference")
        if not 0 <= self.last_layers <= C.FLASH.num_hidden_layers - max(C.FLASH.engram_layer_ids):
            raise ValueError("The suffix must stop at or after the last Engram layer")

    @property
    def pages(self):
        return ((self.context + C.BLOCK_SIZE - 1) // C.BLOCK_SIZE) * self.slots + 1

    @property
    def buckets(self):
        return tuple(next(bucket for bucket in INDEX_CAPACITIES if bucket >= self.context // ratio)
                     for ratio in (1, 2))

    def manifest(self):
        draft = Path(__file__).parent
        base = target_manifest("decode", 16, self.context, slab_rows=16, request_slots=self.slots)
        return {
            "format": "a3-orthrus-draft-v2", "block": self.block, "context": self.context, "slots": self.slots,
            "target": base,
            "last_layers": self.last_layers,
            "draft_sources": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(draft.glob("*.py"))},
        }

    def compile(self, directory, config):
        from dataclasses import replace

        # Each DP group supplies one page table and one visible prefix for the whole block.
        entry = make_packed_draft_graph(
            self.pages, *self.buckets, self.block, last_layers=self.last_layers, single_request_prefix=True,
        )
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        program = entry.compile(config=replace(config, save_kernels=True, save_kernels_dir=str(directory.resolve())))
        (directory / "orthrus_draft_manifest.json").write_text(json.dumps(self.manifest(), indent=2) + "\n")
        return program

    def validate(self, directory):
        directory = Path(directory)
        if json.loads((directory / "orthrus_draft_manifest.json").read_text()) != self.manifest():
            raise ValueError("Draft artifact differs from the A3 source or resident cache geometry")


def make_draft_input_images(block, bucket):
    """Allocate the shared host image layout used by the native and staged proposers."""
    from ..config import BLOCK_SIZE, FLASH
    from ..engram import ENGRAM_K
    from ..config import MAX_LOGIT_ROWS
    from ..replay import DecodeInputs

    capacity = max(16, block)
    template = {
        "draft_embeddings": torch.zeros((2, FLASH.hidden_size), dtype=torch.bfloat16),
        "pre_mix": torch.zeros((capacity, FLASH.hc_mult), dtype=torch.float32),
        "engram_rows": torch.zeros((2, draft_engram_prefix_rows(block), ENGRAM_K), dtype=torch.bfloat16),
        "draft_cos": torch.ones((2, capacity, FLASH.qk_rope_head_dim // 2), dtype=torch.float32),
        "draft_sin": torch.zeros((2, capacity, FLASH.qk_rope_head_dim // 2), dtype=torch.float32),
        "window_rows": torch.full((8, 16), -1, dtype=torch.int32),
        "window_starts": torch.full((8,), -2, dtype=torch.int32),
        "window_spans": torch.tensor(((0, 0, BLOCK_SIZE), (0, 0, 0)), dtype=torch.int32),
        "window_bias": torch.full((1, BLOCK_SIZE), -1e30, dtype=torch.float32),
        "c1a_table": torch.full((1, bucket // BLOCK_SIZE), -1, dtype=torch.int32),
        "c2a_table": torch.full((1, bucket // BLOCK_SIZE), -1, dtype=torch.int32),
        "request_ids": torch.zeros((capacity,), dtype=torch.int32),
        "c1a_visible": torch.zeros((capacity,), dtype=torch.int32),
        "c2a_visible": torch.zeros((capacity,), dtype=torch.int32),
        "logit_row_indices": torch.full((MAX_LOGIT_ROWS,), -1, dtype=torch.int32),
    }
    template["pre_mix"][:, 0] = 1
    return DecodeInputs(template)


@dataclass(frozen=True)
class StudentCapture:
    owner: int
    position: int
    rows: int
    logits: object
    final_state: object
    ffn_tape: dict
    pages: tuple


@dataclass(frozen=True)
class FinalState:
    streams: object
    premix: object


@dataclass(frozen=True)
class _CaptureBinding:
    arguments: tuple
    logits: object
    final_state: FinalState
    tape: dict


class ResidentDraft:
    """Propose one pending block per DP from the target's committed pages."""

    def __init__(self, graphs, program, geometry, head, artifact, *, inputs, counts, upload_workers, capture_inputs=None):
        from .attention_tape import (
            packed_attention_tape_shapes, packed_core_tape_shapes, packed_qkv_tape_shapes, packed_wo_tape_shapes,
        )
        from .ffn_tape import packed_ffn_tape_shapes

        g = graphs
        self.graphs, self.program, self.geometry = g, program, geometry
        self.runtime, self.config = g.runtime, g.config
        self.block, self.pages, self.last_layers = geometry.block, geometry.pages, geometry.last_layers
        self.tp, self.world = C.TP_SIZE, C.EP_SIZE
        self.student = None
        self.last_propose_seconds = {}
        self.inputs, self.upload_workers = inputs, upload_workers
        self.counts = counts
        self.previous_owners = set()
        # Draft and target consume IDs synchronously before the next dispatch.
        self.sampled = g.host_io["packed_sampled_ids"]
        model, block = C.FLASH, geometry.block
        self.ranks = []
        self.capture_inputs = capture_inputs
        capture_banks = {}
        head_banks, manifest, self.resident_head_bytes = bind_head(g.runtime, head, C.EP_SIZE, C.TP_SIZE, artifact)
        self.mask_token_id = manifest["mask_token_id"]
        self._prepare_staging_constants()
        tapes = {
            **packed_ffn_tape_shapes(block, self.last_layers, C.TP_SIZE, model.hidden_size, model.hc_mult),
            **packed_attention_tape_shapes(block, self.last_layers, model.hidden_size, model.hc_mult),
            **packed_wo_tape_shapes(block, self.last_layers, model, C.TP_SIZE),
            **packed_core_tape_shapes(block, self.last_layers, model, C.TP_SIZE),
            **packed_qkv_tape_shapes(block, self.last_layers, model),
        }
        constants = dict(
            window_lookup=packed_history_lookup("fp8"),
            compressed_lookup=packed_history_lookup("fp4"),
            zero_kv=torch.zeros((C.BLOCK_SIZE, model.head_dim), dtype=torch.bfloat16),
            draft_embedding_ids=torch.tensor([0] + [1] * (max(16, block) - 1), dtype=torch.int64),
        )
        residual_shape = (max(16, block), model.hc_mult, model.hidden_size)
        for rank in range(C.EP_SIZE):
            target = g.ranks[0][rank] | g.ranks[1][rank]
            if g.host_cache[rank]["window_cache"].shape[1] != geometry.pages:
                raise ValueError("Draft and target disagree on resident cache pages")
            banks = target | head_banks[rank] | self.inputs.bind(g.runtime, rank)
            banks["x_hc"] = g.runtime.alloc_tensor(residual_shape, torch.float32, worker_id=rank)
            for name, tensor in constants.items():
                banks[name] = g.runtime.alloc_tensor(tensor.shape, tensor.dtype, init=tensor, worker_id=rank)
            for name, (shape, dtype) in tapes.items():
                banks[name] = g.runtime.alloc_tensor(shape, getattr(torch, dtype), worker_id=rank)
            # Inference draft and target dispatch sequentially and have identical output shapes.
            self.ranks.append(banks)
            if self.capture_inputs is not None and rank % C.TP_SIZE == 0:
                capture = self.capture_inputs.bind(g.runtime, rank)
                capture["x_hc"] = g.runtime.alloc_tensor(residual_shape, torch.float32, worker_id=rank)
                capture["logits"] = g.runtime.alloc_tensor(
                    (C.MAX_LOGIT_ROWS, model.vocab_size), torch.float32, worker_id=rank,
                )
                capture_banks[rank] = capture

        self.arguments = []
        capture_parameters = {}
        capture_owner_index = None
        capture_fields = next(iter(capture_banks.values()), {})
        ranks = tuple(range(C.EP_SIZE))
        for parameter in program._get_metadata()[0]:
            name = parameter.name.removesuffix("__ssa_v0")
            if name == "ffn_capture_owner":
                value = -1
                capture_owner_index = len(self.arguments)
            elif name == "moe_num_tokens":
                value = self.counts
            elif name == "execute_layers":
                continue
            else:
                value = resident_graph_argument([rank[name] for rank in self.ranks], ranks, parameter)
                if name in capture_fields:
                    capture_parameters[name] = (len(self.arguments), parameter)
            self.arguments.append(value)
        # Each capture owner has a fixed bank for the life of this worker.
        self._capture_bindings = {}
        for owner, bank in capture_banks.items():
            arguments = self.arguments.copy()
            arguments[capture_owner_index] = owner
            for name, (index, parameter) in capture_parameters.items():
                shards = [bank[name] if rank == owner else self.ranks[rank][name] for rank in ranks]
                arguments[index] = resident_graph_argument(shards, ranks, parameter)
            tape = {rank: {name: tensor for name, tensor in self.ranks[rank].items()
                           if name.startswith(("attention_tape_", "ffn_tape_"))}
                    for rank in range(owner, owner + self.tp)}
            self._capture_bindings[owner] = _CaptureBinding(
                tuple(arguments), bank["logits"], FinalState(bank["x_hc"], bank["pre_mix"]), tape,
            )
        g.runtime.run(program, *self.arguments, 0, config=g.config)

    def _prepare_staging_constants(self):
        """Seed the peer image with data shared by every Draft round."""
        g = self.graphs
        image = self.inputs.fields[1]
        mask = self.mask_token_id
        self._anchor_token = torch.empty(1, dtype=torch.int64)
        self._logit_rows = torch.arange(C.MAX_LOGIT_ROWS, dtype=torch.int32)
        self._window_rows = image["window_rows"].numpy().reshape(-1)
        self._window_starts = image["window_starts"].numpy()
        self._window_bias = image["window_bias"].numpy()[0]
        self._index_bucket = self.geometry.buckets[0]
        self._page_capacity = self.geometry.pages
        self._index_controls = tuple(
            (image[f"{family}_table"].numpy()[0], image[f"{family}_visible"].numpy())
            for family in ("c1a", "c2a")
        )
        image["pre_mix"].copy_(self.inputs.fields[0]["pre_mix"])
        image["draft_embeddings"][1].copy_(g.weights.lookup_rows(torch.tensor([mask], dtype=torch.int64))[0])
        prefix = draft_engram_prefix_rows(self.geometry.block)
        self._live_engram_rows = min(prefix, C.FLASH.engram_max_ngram_size)
        if prefix > self._live_engram_rows:
            # The last row's longest n-gram consists exclusively of mask IDs.
            masked = g.engram.lookup([mask] * self._live_engram_rows, self._live_engram_rows, commit=False)
            image["engram_rows"][:, -1].copy_(masked[:, -1])

    def _stage(self, handle, position, pages, anchor, candidates):
        block = self.geometry.block
        g = self.graphs
        embedding = g.weights.lookup_rows(self._anchor_token.fill_(anchor))[0]
        prefix = self._live_engram_rows
        provisional = [anchor] + [self.mask_token_id] * (prefix - 1)
        engram = g.engram.lookup(provisional, prefix, position, request_id=handle, commit=False)
        window = window_plan(pages, position, self._page_capacity)
        _, physical, visible = packed_index_prefix(pages, position, 1, bucket=self._index_bucket)
        page_ids = physical.numpy()
        half_visible = visible // 2
        half_pages = (half_visible + C.BLOCK_SIZE - 1) // C.BLOCK_SIZE
        image = self.inputs.fields[1]
        image["draft_embeddings"][0].copy_(embedding)
        image["engram_rows"][:, :prefix].copy_(engram)
        for name, table in zip(("draft_cos", "draft_sin"), g.rope_tables, strict=True):
            image[name][:, :block].copy_(table[:, position:position + block])
        self._window_rows[:] = window.rows
        self._window_starts[:] = window.contiguous_starts
        self._window_bias.fill(0.)
        self._window_bias[position:] = -1e30
        for (table, lengths), count, length in zip(
            self._index_controls, (len(page_ids), half_pages), (visible, half_visible), strict=True,
        ):
            table[:count] = page_ids[:count]
            table[count:] = -1
            lengths.fill(length)
        # The TP owner and peers share inputs, including padding. Only the owner
        # emits logits, so patch its indices after copying the peer image.
        self.inputs.images[2].copy_(self.inputs.images[1])
        indices = self.inputs.fields[2]["logit_row_indices"]
        indices[:candidates].copy_(self._logit_rows[:candidates])

    def _upload_ranks(self, ranks, owner, *, capture_owner=False):
        upload = self.inputs.upload
        if capture_owner:
            capture = self.capture_inputs.devices[owner]
            transfers = [self.upload_workers.submit(upload, self.runtime, owner, owner, destination=capture)]
            ranks = range(owner + 1, owner + C.TP_SIZE)
        else:
            transfers = []
        transfers.extend(self.upload_workers.submit(upload, self.runtime, rank, owner) for rank in ranks)
        # No shared image can be restaged until every rank stops reading it,
        # including after a failed transfer.
        wait(transfers)
        for transfer in transfers:
            transfer.result()

    def propose(self, session, handle, anchor, candidates, *, capture_rows=0):
        capture = (handle, capture_rows) if capture_rows else None
        return self.propose_batch(session, [(handle, anchor, candidates)], capture=capture)[handle]

    def propose_batch(self, session, queries, *, capture=None):
        """Draft one query per active DP group in one distributed forward."""
        start = perf_counter()
        block = self.geometry.block
        g = self.graphs
        groups = {}
        for handle, anchor, candidates in queries:
            record = session._lookup(handle)
            owner = handle.dp * C.TP_SIZE
            if owner in groups:
                raise ValueError("Draft expects at most one request per DP group")
            if not (0 < candidates < block and candidates <= C.MAX_LOGIT_ROWS
                    and record.prompt_length <= record.committed <= self.geometry.context - block):
                raise ValueError("Draft block or candidate count exceeds the resident request geometry")
            groups[owner] = (record, anchor, candidates)
        if not groups:
            raise ValueError("Empty draft dispatch")

        capture_owner, capture_rows = -1, 0
        if capture is not None:
            handle, capture_rows = capture
            capture_owner = handle.dp * C.TP_SIZE
            if (capture_owner not in groups or groups[capture_owner][0].handle is not handle
                    or self.student is not None or not self.last_layers
                    or not 1 <= capture_rows < block or capture_rows > C.MAX_LOGIT_ROWS):
                raise ValueError("Draft capture requires a vacant online tape and valid student row count")

        stage_seconds = perf_counter() - start
        owners = set(groups)
        active = next(iter(groups))
        idle = (rank for owner in self.previous_owners - owners for rank in range(owner, owner + C.TP_SIZE))
        self._upload_ranks(idle, active)
        self.counts.zero_()
        for owner, (record, anchor, candidates) in groups.items():
            mark = perf_counter()
            rows = max(candidates, capture_rows) if owner == capture_owner else candidates
            self._stage(record.handle, record.committed, record.pages, anchor, rows)
            stage_seconds += perf_counter() - mark
            ranks = range(owner, owner + C.TP_SIZE)
            # Capturing remaps the owner's input parameters to the capture bank.
            # Upload there directly alongside the peers' ordinary images.
            self._upload_ranks(ranks, owner, capture_owner=owner == capture_owner)
            self.counts[owner:owner + C.TP_SIZE] = block
        self.previous_owners = owners

        arguments = self.arguments
        student = None
        if capture is not None:
            record = groups[capture_owner][0]
            binding = self._capture_bindings[capture_owner]
            arguments = binding.arguments
            student = StudentCapture(
                capture_owner, record.committed, capture_rows, binding.logits,
                binding.final_state, binding.tape, tuple(record.pages),
            )
        submitted = perf_counter()
        g.runtime.run(self.program, *arguments, 1, config=g.config)
        completed = perf_counter()
        proposals = {}
        for owner, (record, _, candidates) in groups.items():
            rows = max(candidates, capture_rows) if owner == capture_owner else candidates
            sampled = self.sampled[:rows]
            source = self.ranks[owner]["sampled_ids"]
            g.runtime.copy_from(sampled.data_ptr(), source.data_ptr, sampled.nbytes, worker_id=owner)
            ids = sampled[:, :C.SAMPLED_FINITE_COLUMN + 1].tolist()
            if any(row[C.SAMPLED_FINITE_COLUMN] != 1 for row in ids):
                raise FloatingPointError("Nonfinite Orthrus draft logits")
            proposals[record.handle] = [row[0] for row in ids[:candidates]]
        if student is not None:
            self.student = student
        self.last_propose_seconds = dict(
            draft_stage=stage_seconds, draft_upload_and_bind=submitted - start - stage_seconds,
            draft_graph=completed - submitted, draft_readback=perf_counter() - completed,
        )
        return proposals
