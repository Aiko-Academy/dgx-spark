# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp n-gram embeddings with device, host, disk, peer and checkpoint-mapped storage."""

import mmap
import os
from collections.abc import Iterable

import regex as re
import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config
from vllm.distributed import get_engram_dp_group, get_etp_group, get_tp_group
from vllm.distributed.engram_pool import EngramTable, get_engram_pool
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import is_fp8
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter, sp_shard
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import round_up
from vllm.utils.platform_utils import is_uva_available

from ..common.ngram_embedding import (
    Qwen4ExpPLEDeviceEmbedding,
    Qwen4ExpPLEEmbedding,
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
    Qwen4ExpPLENvFp4EmbeddingMethod,
    Qwen4ExpPLEPinnedHostEmbedding,
    Qwen4ExpPLESharedHostEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)
from ..common.ops.ple import ple_ngram_ids
from .host_staged_embedding import (
    Qwen4ExpPLEHostMemoryEmbedding,
    Qwen4ExpPLEHostStagedEmbedding,
)
from .ple_pageable import (
    MappedTable,
    discover_table_layout,
    require_pageable_access,
    verify_shard_bytes,
)

logger = init_logger(__name__)

__all__ = [
    "Qwen4ExpPLEDeviceEmbedding",
    "Qwen4ExpPLEEmbedding",
    "Qwen4ExpPLEEmbeddingMethod",
    "Qwen4ExpPLEDiskOffloadEmbedding",
    "Qwen4ExpPLEFp8EmbeddingMethod",
    "Qwen4ExpPLEHostMemoryEmbedding",
    "Qwen4ExpPLEHostStagedEmbedding",
    "Qwen4ExpPLENvFp4EmbeddingMethod",
    "Qwen4ExpPLEPageableHostEmbedding",
    "Qwen4ExpPLEPinnedHostEmbedding",
    "Qwen4ExpPLEUnquantizedEmbeddingMethod",
    "Qwen4ExpNGramEmbedding",
]


def _maps_entry(ptr: int) -> tuple[str, int]:
    """Return the path and file offset of `ptr` from `/proc/self/maps`."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            low, high = (int(bound, 16) for bound in fields[0].split("-"))
            if low <= ptr < high:
                path = fields[5].rstrip("\n") if len(fields) > 5 else ""
                return path, ptr - low + int(fields[2], 16)
    return "", 0


class Qwen4ExpPLEDiskOffloadEmbedding(Qwen4ExpPLEHostStagedEmbedding):
    """PLE rows read on the host from the checkpoint shard files.

    No table is allocated; the rows stay in the safetensors files.
    Every ETP rank stages full rows, so no ETP reduction is needed.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._distinct_rows = {
            name: torch.empty_like(host).view(torch.uint8).flatten(0, 1)
            for name, (_, host) in self._planes.items()
        }
        self._dummy = get_current_vllm_config().load_config.load_format == "dummy"
        self._shards: dict[str, dict[int, torch.Tensor]] = {n: {} for n in self._planes}
        self._shard_size = 0
        self._bound = False
        self._fds: dict[str, int] = {}
        self._sources: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Allocate no rows; they stay in the checkpoint files."""
        return torch.empty(0, embedding_dim, dtype=dtype)

    def accept_checkpoint_shard(
        self,
        shard_index: int,
        loaded_weight: torch.Tensor,
        shard_size: int,
        name: str,
    ) -> None:
        """Keep a checkpoint shard as a zero-copy byte view of its storage."""
        if self._bound:
            raise RuntimeError("PLE disk offload does not support weight reload")
        dtype = getattr(self, name).dtype
        if loaded_weight.dtype != dtype:
            raise ValueError(
                f"PLE shard {name} dtype {loaded_weight.dtype} must match the "
                f"embedding dtype {dtype}; disk offload serves rows as stored"
            )
        if shard_index in self._shards[name]:
            raise ValueError(f"Duplicate PLE embedding shard {shard_index} {name}")
        self._shards[name][shard_index] = loaded_weight.view(torch.uint8)
        self._shard_size = shard_size

    def bind_file_shards(self) -> None:
        """Record each shard's file and offset and release the loader's views."""
        if self._bound or self._dummy:
            self._bound = True
            return
        for name, shards in self._shards.items():
            rows = sum(shard.shape[0] for shard in shards.values())
            if rows != self.org_vocab_size:
                raise ValueError(
                    f"PLE {name} shards cover {rows} of {self.org_vocab_size} rows"
                )
            fds, bases = torch.zeros(2, len(shards)).long()
            for index, shard in shards.items():
                # The loader hands over mmap views, so find their files here.
                path, offset = _maps_entry(shard.data_ptr())
                if not path or not os.path.isfile(path):
                    raise ValueError(
                        f"PLE embedding shard {index} {name} is not a "
                        f"file-backed view ({path or 'anonymous'})"
                    )
                if path not in self._fds:
                    self._fds[path] = os.open(path, os.O_RDONLY)
                fds[index], bases[index] = self._fds[path], offset
            self._sources[name] = (fds, bases)
        self._shards.clear()
        self._bound = True

    def _gather_host_rows(self, ids: torch.Tensor) -> None:
        num_tokens = ids.shape[0]
        if not self._fds:
            for _, host in self._planes.values():
                host[:num_tokens].view(torch.uint8).zero_()
            return
        ids, inverse = ids.flatten().unique(return_inverse=True)
        if ids.numel() and not 0 <= ids[0] <= ids[-1] < self.org_vocab_size:
            raise IndexError(f"PLE id out of range for {self.org_vocab_size} rows")
        shard = ids // self._shard_size
        local = ids - shard * self._shard_size
        for name, (_, host) in self._planes.items():
            rows = self._distinct_rows[name][: ids.numel()]
            self._read_rows(name, shard, local, rows)
            out = host[:num_tokens].flatten(0, 1).view(torch.uint8)
            torch.index_select(rows, 0, inverse, out=out)

    def _read_rows(
        self,
        name: str,
        shard: torch.Tensor,
        local: torch.Tensor,
        rows: torch.Tensor,
    ) -> None:
        """Read one plane's rows for sorted distinct ids into `rows`."""
        fds, bases = self._sources[name]
        page, row_bytes = mmap.PAGESIZE, rows.shape[1]
        start = bases[shard] + local * row_bytes
        first, last = start // page, (start + row_bytes - 1) // page
        run = torch.ones_like(first, dtype=torch.bool)
        run[1:] = (first[1:] > last[:-1] + 1) | (shard[1:] != shard[:-1])
        # Queue every page run before the serial reads.
        for fd, lo, hi in zip(
            fds[shard[run]].tolist(),
            first[run].tolist(),
            last[run.roll(-1)].tolist(),
        ):
            os.posix_fadvise(
                fd, lo * page, (hi - lo + 1) * page, os.POSIX_FADV_WILLNEED
            )
        for row, fd, offset in zip(rows.numpy(), fds[shard].tolist(), start.tolist()):
            if os.preadv(fd, [row], offset) != row_bytes:
                raise ValueError(
                    f"PLE shard file {os.readlink(f'/proc/self/fd/{fd}')} is "
                    f"truncated at offset {offset}"
                )


class Qwen4ExpPLEPoolEmbedding(Qwen4ExpPLEDeviceEmbedding, WeightReloadValidator):
    """Serve FP8 PLE rows from shards split over an NVLink or RDMA peer group."""

    def validate_weight_reload(self) -> None:
        raise RuntimeError(
            "Qwen4Exp Engram pool tables cannot reload weights; restart the group"
        )

    def __init__(
        self,
        *args,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        num_ngram_heads: int,
        max_total_tokens: int,
        **kwargs,
    ) -> None:
        if not isinstance(embedding_method, Qwen4ExpPLEFp8EmbeddingMethod):
            raise ValueError("Qwen4Exp Engram pool requires an FP8 PLE table")
        self._max_items = max_total_tokens * num_ngram_heads
        self.table: EngramTable | None = None
        self._loaded_ranges: list[tuple[int, int]] = []
        super().__init__(*args, embedding_method=embedding_method, **kwargs)
        if self.table is not None:
            start = self.table.row_start
            end = start + self.table.shard.shape[0]
            self.shard_indices.org_vocab_start_index = start
            self.shard_indices.org_vocab_end_index = end
            self.shard_indices.padded_org_vocab_start_index = start
            self.shard_indices.padded_org_vocab_end_index = end
            self.num_org_embeddings_per_partition = end - start
            if get_current_vllm_config().load_config.load_format == "dummy":
                self._loaded_ranges.append((start, end))

    def allocate_embedding_weight(
        self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        if torch.get_default_device().type == "meta":
            return torch.empty(num_embeddings, embedding_dim, dtype=dtype)
        self.pool = get_engram_pool(self._max_items, embedding_dim)
        self.table = self.pool.table(num_embeddings, embedding_dim, self.prefix)
        return self.table.shard.view(dtype)

    def process_weights_after_loading(self) -> None:
        if self.table is None or self.weight.data_ptr() != self.table.shard.data_ptr():
            raise RuntimeError("Qwen4Exp PLE weight must alias its Engram pool shard")
        start = self.table.row_start
        end = start + self.table.shard.shape[0]
        cursor = start
        for first, last in sorted(self._loaded_ranges):
            if first != cursor:
                raise RuntimeError(f"Missing or overlapping PLE rows at {cursor}")
            cursor = last
        if cursor != end:
            raise RuntimeError(f"PLE rows covered through {cursor}, expected {end}")
        self.pool.ready(self.table)

    def record_checkpoint_rows(self, start: int, end: int) -> None:
        assert self.table is not None
        first = max(start, self.table.row_start)
        last = min(end, self.table.row_start + self.table.shard.shape[0])
        if first < last:
            self._loaded_ranges.append((first, last))

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        assert self.table is not None
        rows = self.pool.lookup([self.table], ngram_ids.unsqueeze(-2))[0]
        return rows[..., : self.embedding_dim].view(self.weight.dtype)


# Aiko Academy (port v0.35.0): the mapped class and resolve_checkpoint_files sit
# after upstream's disk-offload class and its new Engram pool class, verbatim from
# the v0.34.0 port, before Qwen4ExpNGramEmbedding as before.
class Qwen4ExpPLEPageableHostEmbedding(Qwen4ExpPLEPinnedHostEmbedding):
    """PLE table read in place from the checkpoint's safetensors files.

    For GPUs that dereference pageable host memory through the host page tables
    (e.g. unified-memory GB10). There is no table-sized device or pinned
    allocation and no resident duplicate of the table: its rows stay in the page
    cache as clean, file-backed pages that the kernel can drop and re-read, shared
    between processes. The prefetch buffer, ETP reduction and finalize path are
    inherited from the pinned-host backend; the lookup itself runs on the current
    stream (not the pinned backend's side stream) and gathers from the mapping.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        params_dtype: torch.dtype,
        padding_size: int,
        prefix: str,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        num_ngram_heads: int = 1,
        max_total_tokens: int = 0,
        data_parallel_rank: int = 0,
        reduce_results: bool = True,
    ) -> None:
        if isinstance(embedding_method, Qwen4ExpPLENvFp4EmbeddingMethod):
            # Aiko Academy, port to vLLM v0.33.0: the mapped gather copies raw rows of
            # embedding_dim values; packed NVFP4 rows (vllm#56273) need a decode it lacks.
            raise NotImplementedError(
                "Engram checkpoint_mapped serves BF16 and FP8 PLE tables, not NVFP4"
            )
        device = torch.device("cuda", torch.accelerator.current_device_index())
        require_pageable_access(device.index)
        if not torch.cuda.get_device_properties(device).is_integrated:
            logger.warning_once(
                "Engram checkpoint_mapped has been validated only on integrated "
                "unified-memory GPUs (DGX Spark / GB10). This device also reads "
                "pageable host memory through the host page tables (e.g. Grace "
                "Hopper / Grace Blackwell over NVLink-C2C), but performance and "
                "correctness there are untested."
            )
        # Skip the pinned-host constructor: there is no host tensor to view.
        Qwen4ExpPLEEmbedding.__init__(
            self,
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            padding_size=padding_size,
            prefix=prefix,
            embedding_method=embedding_method,
            num_ngram_heads=num_ngram_heads,
            max_total_tokens=max_total_tokens,
            data_parallel_rank=data_parallel_rank,
            reduce_results=reduce_results,
        )
        layer_match = re.search(r"layers\.(\d+)\.", prefix)
        if layer_match is None:
            raise ValueError(f"Cannot derive the decoder layer index from {prefix}")
        self.layer_index = int(layer_match.group(1))
        vllm_config = get_current_vllm_config()
        self._model_config = vllm_config.model_config
        self._load_config = vllm_config.load_config
        self._load_format = str(vllm_config.load_config.load_format)
        self.table: MappedTable | None = None
        self._rebind_pending = False
        self._pending_table: MappedTable | None = None
        self._reload_error: Exception | None = None
        self._device = device
        self._prefetch_stream = torch.cuda.Stream(device=device)
        self._prefetch_buffer = torch.empty(
            max_total_tokens * self.etp_data_parallel_size,
            num_ngram_heads,
            self.embedding_dim,
            dtype=self.weight.dtype,
            device=device,
        )
        self._output_dim = num_ngram_heads * self.embedding_dim

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """No storage: rows are read from the mapped checkpoint files."""
        del num_embeddings
        return torch.empty(0, embedding_dim, dtype=dtype, device="cpu")

    def current_table(self) -> MappedTable | None:
        """The mapping in use now (rebuilt when a reload remaps the files)."""
        return self.table

    def record_incoming_shard(
        self, checkpoint_start: int, loaded_weight: torch.Tensor
    ) -> None:
        """Account for a shard delivered by a (re)load.

        On the first load the loader streams the very files that get mapped, so
        nothing is compared. On a reload (a table is already bound), the files
        the loader now points at are mapped and every incoming shard is compared
        with them in full: a reload from disk (``weights_path``) streams those
        same files and matches, while PLE weights delivered from memory (e.g.
        weight sync) cannot be served from a file mapping and are rejected.
        """
        if self._reload_error is not None:
            # A rejected load raised out of load_weights; a shard arriving now
            # starts a new load attempt, verified from scratch.
            self._reload_error = None
            self._pending_table = None
        self._rebind_pending = True
        if self.table is None:
            return
        try:
            if self._pending_table is None:
                self._pending_table = self._map_checkpoint_files()
            verify_shard_bytes(self._pending_table, checkpoint_start, loaded_weight)
        except Exception as e:
            self._reload_error = e
            raise

    def bind_storage_after_loading(self) -> None:
        """(Re)map this layer's shards once the checkpoint is on local disk."""
        if self.table is not None and not self._rebind_pending:
            return
        self._bind()

    def _map_checkpoint_files(self) -> MappedTable:
        layout = discover_table_layout(
            resolve_checkpoint_files(self._model_config, self._load_config),
            self.layer_index,
            self.org_vocab_size,
            self.embedding_dim,
            self.weight.dtype,
            int(getattr(self._model_config.hf_text_config, "split_ngram_parts", 512)),
        )
        return MappedTable(layout, self._device)

    def _bind(self) -> None:
        if self._reload_error is not None:
            # A rejected reload stays rejected until a load succeeds; never fall
            # back to the previous mapping.
            raise RuntimeError(
                "The last weight load was rejected by checkpoint_mapped PLE storage"
            ) from self._reload_error
        if self._load_format == "dummy":
            table = MappedTable.zeros(
                self.org_vocab_size,
                self.embedding_dim * self.weight.dtype.itemsize,
                self._device,
            )
        else:
            table = self._pending_table or self._map_checkpoint_files()
        # Commit only after everything above succeeded.
        self.table = table
        self._pending_table = None
        self._rebind_pending = False
        if table.layout is not None:
            logger.info(
                "Mapped PLE table of layer %d in place: %d rows x %d B from %d "
                "files; no table-sized device or pinned allocation",
                self.layer_index,
                table.layout.num_rows,
                table.layout.row_bytes,
                len({shard.path for shard in table.layout.shards}),
            )

    def _lookup_on_current_stream(self, ngram_ids: torch.Tensor) -> None:
        if self._rebind_pending or self._reload_error is not None:
            # A reload delivered shards but its processing did not rebind (a
            # layer without loadable elements is only restored): rebind now,
            # or raise if that reload was rejected.
            self._bind()
        buffer = self._prefetch_buffer
        assert buffer is not None, "allocated in __init__"
        slot_size, _ = self._get_dp_gather_slot(ngram_ids.shape[0])
        gathered_ids = self._gather_dp_ids(ngram_ids, slot_size)
        self._lookup(gathered_ids, output=buffer[: gathered_ids.shape[0]])

    @eager_break_during_capture
    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        """Look up on the current stream, not the pinned backend's side stream.

        With the side-stream lookup, greedy outputs on GB10 were not reproducible
        within one server start (identical prompts matched in 2 of 8, logprobs
        differed by up to 1.4); on the current stream they matched in 8 of 8 with
        zero logprob difference. The CPU page prefetch already runs ahead of the
        step, so the side stream buys no overlap worth keeping here.
        """
        self._lookup_on_current_stream(ngram_ids)

    def _join_prefetch_stream(self) -> None:
        """Nothing to join: start_prefetch ran the lookup on the current stream.

        Joining the side stream anyway fails a FULL cudagraph capture, because
        that stream is never part of the capture
        (cudaErrorStreamCaptureIsolation).
        """

    def _lookup(
        self,
        input_ids: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather this rank's rows from the mapped files; zeros elsewhere."""
        if self.table is None:
            raise RuntimeError("PLE checkpoint mapping was not bound after loading")
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if output is None:
            output = torch.empty(
                expected_shape, dtype=self.weight.dtype, device=input_ids.device
            )
        elif (
            tuple(output.shape) != expected_shape
            or output.dtype != self.weight.dtype
            or output.device != input_ids.device
        ):
            raise ValueError(
                "PLE prefetch output must match the input shape, weight dtype, "
                "and input device"
            )
        self.table.gather_into(
            input_ids.reshape(-1).long(),
            output.view(torch.uint8).reshape(-1, self.table.row_bytes),
            self.shard_indices.org_vocab_start_index,
            self.shard_indices.org_vocab_end_index,
        )
        return output


def resolve_checkpoint_files(model_config, load_config) -> list[str]:
    """The safetensors files the loader read, resolved exactly as it resolves them.

    Reuses the default loader's preparation so ``--download-dir``, subfolders
    and the ``model.safetensors.index.json`` filter all apply. The weights are
    already local by the time the storage is bound, so nothing is downloaded.
    """
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    _, files, use_safetensors, _ = DefaultModelLoader(load_config)._prepare_weights(
        model_config.model_weights or model_config.model,
        None,
        model_config.revision,
        fall_back_to_pt=False,
        allow_patterns_overrides=None,
    )
    if not use_safetensors:
        raise ValueError("Engram checkpoint_mapped requires a safetensors checkpoint")
    return files


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PLE_LAYER_PRIME = 10007

    @classmethod
    def _splitmix64(cls, value: int) -> int:
        """Mix an integer into a deterministic unsigned 64-bit value."""
        value = (value + cls._SPLITMIX_GAMMA) & cls._MASK64
        value = ((value ^ (value >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        value = ((value ^ (value >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (value ^ (value >> 31)) & cls._MASK64

    @staticmethod
    def _is_prime_64(value: int) -> bool:
        """Return whether a 64-bit integer is prime."""
        if value < 2:
            return False
        for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if value % prime == 0:
                return value == prime
        exponent = value - 1
        shifts = 0
        while exponent % 2 == 0:
            exponent //= 2
            shifts += 1
        for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
            if base % value == 0:
                continue
            witness = pow(base, exponent, value)
            if witness in (1, value - 1):
                continue
            for _ in range(shifts - 1):
                witness = pow(witness, 2, value)
                if witness == value - 1:
                    break
            else:
                return False
        return True

    @classmethod
    def _nth_prime_after(cls, start: int, count: int) -> int:
        """Return the `count`-th prime strictly greater than `start`."""
        prime = int(start)
        for _ in range(count):
            candidate = prime + 1
            if candidate <= 2:
                prime = 2
                continue
            if candidate % 2 == 0:
                candidate += 1
            while not cls._is_prime_64(candidate):
                candidate += 2
            prime = candidate
        return prime

    @classmethod
    def _make_layer_multipliers(
        cls,
        *,
        ngram_size: int,
        unigram_vocab_size: int,
        seed: int,
        ple_dense_layer_id: int,
    ) -> list[int]:
        """Build deterministic hash multipliers for one PLE layer."""
        max_multiplier = ((1 << 63) - 1) // unigram_vocab_size
        half_bound = max(1, max_multiplier // 2)
        base_seed = seed + cls._PLE_LAYER_PRIME * ple_dense_layer_id
        multipliers = []
        for index in range(ngram_size):
            value = base_seed + cls._SPLITMIX_GAMMA * (index + 1)
            multipliers.append(2 * (cls._splitmix64(value) % half_bound) + 1)
        return multipliers

    @classmethod
    def _make_vocab_layout(
        cls,
        *,
        ngram_vocab_size_base: int,
        ngram_heads: int,
        ple_dense_layer_id: int,
    ) -> tuple[list[int], list[int], int]:
        """Build per-head vocabulary sizes, offsets, and total row count."""
        sizes: list[int] = []
        offsets: list[int] = []
        offset = 0
        for local_head in range(ngram_heads):
            global_head = ple_dense_layer_id * ngram_heads + local_head
            size = cls._nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(offset)
            offset += size
        return sizes, offsets, offset

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_dense_layer_id: int,
        max_total_tokens: int,
        *,
        data_parallel_rank: int,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
        use_sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.use_sequence_parallel = use_sequence_parallel
        self.embedding_dim = embedding_dim
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if embedding_dim % self.ngram_heads:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{embedding_dim} % {self.ngram_heads} != 0"
            )
        self.head_dim = embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 512))
        if self.split_ngram_parts <= 0:
            raise ValueError("split_ngram_parts must be positive")

        multipliers = self._make_layer_multipliers(
            ngram_size=self.ngram_size,
            unigram_vocab_size=self.unigram_vocab_size,
            seed=int(getattr(config, "seed", 1234)),
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "layer_multipliers",
            torch.tensor(multipliers, dtype=torch.long),
            persistent=True,
        )

        sizes, offsets, total_vocab_size = self._make_vocab_layout(
            ngram_vocab_size_base=int(config.ngram_vocab_size_base),
            ngram_heads=self.ngram_heads,
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=True,
        )
        divisor = int(config.make_ngram_vocab_size_divisible_by)
        padded_vocab_size = round_up(total_vocab_size, divisor)
        embedding_prefix = f"{prefix}.ngram_embedding"
        embedding_quant_method = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
            quant_config,
            embedding_prefix,
            getattr(config, "ple_embedding_dtype", None),
        )
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        engram_config = get_current_vllm_config().engram_config
        # Aiko Academy (port v0.35.0): upstream's class choice is now one chained
        # expression; checkpoint_mapped is read first, as on v0.34.0, then upstream's
        # order (pool, disk_offload, shared host, cpu_offload, device) unchanged.
        # EngramConfig refuses checkpoint_mapped with peer_group_size or disk_offload.
        embedding_cls: type[Qwen4ExpPLEEmbedding] = (
            Qwen4ExpPLEPageableHostEmbedding
            if engram_config is not None and engram_config.checkpoint_mapped
            else Qwen4ExpPLEPoolEmbedding
            if engram_config is not None and engram_config.peer_group_size
            else Qwen4ExpPLEDiskOffloadEmbedding
            if engram_config is not None and engram_config.disk_offload
            else Qwen4ExpPLESharedHostEmbedding
            if engram_config is not None
            and engram_config.dp_shared_memory
            and get_engram_dp_group() is not None
            else Qwen4ExpPLEPinnedHostEmbedding
            if engram_config is not None and engram_config.cpu_offload
            else Qwen4ExpPLEDeviceEmbedding
        )
        # Aiko Academy (port v0.35.0): the mapped class subclasses the pinned-host
        # one but needs no UVA view (it checks pageable access itself); upstream's
        # fallback to a host-RAM copy of the whole table must not replace it.
        if (
            issubclass(embedding_cls, Qwen4ExpPLEPinnedHostEmbedding)
            and embedding_cls is not Qwen4ExpPLEPageableHostEmbedding
            and not is_uva_available()
        ):
            logger.info_once(
                "UVA is unavailable; staging the CPU-offloaded PLE rows from host RAM."
            )
            embedding_cls = Qwen4ExpPLEHostMemoryEmbedding
        # Disk-offload state is loader-owned, and processed-weight loading cannot
        # materialize the ordinary attributes used by host staging.
        if embedding_cls in (
            Qwen4ExpPLEDiskOffloadEmbedding,
            Qwen4ExpPLEHostMemoryEmbedding,
        ):
            embedding_quant_method.supports_pre_processed_weights = False
        # A TP reduce-scatter covers all vocabulary owners only when ETP=TP.
        # Disk-offload ranks hold full rows, so they only shard tokens.
        self.use_reduce_scatter = (
            self.use_sequence_parallel
            and get_etp_group().world_size == get_tp_group().world_size
            and embedding_cls is not Qwen4ExpPLEDiskOffloadEmbedding
        )
        self.ngram_embedding = embedding_cls(
            padded_vocab_size,
            self.head_dim,
            params_dtype=params_dtype,
            padding_size=divisor,
            prefix=embedding_prefix,
            embedding_method=embedding_quant_method,
            num_ngram_heads=self.ngram_heads,
            max_total_tokens=max_total_tokens,
            data_parallel_rank=data_parallel_rank,
            reduce_results=not self.use_reduce_scatter,
        )
        if self.ngram_embedding.supports_prefetch:
            # The side-stream lookup outlives eager-break args, whose
            # graph-pool storage later segments may reuse.
            self._prefetch_ids = torch.empty(
                max_total_tokens, self.ngram_heads, dtype=torch.long
            )
        weight = self.ngram_embedding.weight
        logger.info(
            "Initialized PLE embedding %s: "
            "quantization_config=%s, quantization_method=%s, "
            "weight_dtype=%s, weight_device=%s, pinned=%s",
            embedding_prefix,
            type(quant_config).__name__,
            type(embedding_quant_method).__name__,
            weight.dtype,
            weight.device,
            weight.is_pinned(),
        )

    def process_weights_after_loading(self) -> None:
        if self.ngram_embedding.supports_prefetch and self._prefetch_ids.is_meta:
            self._prefetch_ids = torch.empty_like(
                self._prefetch_ids, device=self.layer_multipliers.device
            )

    @staticmethod
    def _shift_precompute(
        tokens: torch.Tensor, eos_token_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.dim() != 2:
            raise ValueError("tokens must be a 2D tensor")
        batch_size, seq_len = tokens.shape
        positions = torch.arange(seq_len, device=tokens.device, dtype=torch.int64)
        eos_positions = torch.where(tokens == eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            [
                eos_positions.new_full((batch_size, 1), -1),
                previous_eos_inclusive[:, :-1],
            ],
            dim=1,
        )
        return positions, positions.unsqueeze(0) - previous_eos - 1

    @staticmethod
    def _shift_apply(
        tokens: torch.Tensor,
        positions: torch.Tensor,
        position_in_segment: torch.Tensor,
        shift: int,
        eos_token_id: int,
    ) -> torch.Tensor:
        if shift == 0:
            return tokens
        source = positions - shift
        gather_indices = source.clamp_min(0).unsqueeze(0).expand(tokens.shape[0], -1)
        shifted = tokens.gather(1, gather_indices)
        valid = (source.unsqueeze(0) >= 0) & (position_in_segment >= shift)
        return torch.where(valid, shifted, tokens.new_full((), eos_token_id))

    def compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute n-gram embedding indices for the current request layout."""
        input_ids = input_ids.reshape(-1)
        num_reqs = query_start_loc.numel() - 1
        num_tokens = input_ids.shape[0]

        if input_ids.is_cuda:
            return ple_ngram_ids(
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                layer_multipliers=self.layer_multipliers,
                ngram_heads_vocab_sizes=self.ngram_heads_vocab_sizes,
                ngram_heads_offsets=self.ngram_heads_offsets,
                eos_token_id=self.eos_token_id,
                heads_per_ngram=self.heads_per_ngram,
                output=output,
            )
        input_ids = input_ids.long()
        query_start_loc = query_start_loc.long()
        positions = torch.arange(num_tokens, device=input_ids.device, dtype=torch.int64)
        packed = torch.full(
            (num_reqs, num_tokens),
            self.eos_token_id,
            device=input_ids.device,
            dtype=torch.int64,
        )
        request_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        request_indices.clamp_(max=num_reqs - 1)
        columns = (positions - query_start_loc[request_indices]).clamp(
            0, packed.shape[1] - 1
        )
        packed[request_indices, columns] = input_ids
        ngram_context = ngram_context[:num_reqs].to(
            device=input_ids.device, dtype=torch.long
        )

        context = torch.cat([ngram_context, packed], dim=-1)
        positions_2d, position_in_segment = self._shift_precompute(
            context, self.eos_token_id
        )
        shifted = [context]
        for shift in range(1, self.ngram_size):
            shifted.append(
                self._shift_apply(
                    context,
                    positions_2d,
                    position_in_segment,
                    shift,
                    self.eos_token_id,
                )
            )
        adjusted_columns = columns + self.ngram_size - 1
        id_blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for index in range(1, ngram):
                mixed = torch.bitwise_xor(
                    mixed, shifted[index] * self.layer_multipliers[index]
                )
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ids = torch.remainder(mixed.unsqueeze(-1), sizes) + offsets
            id_blocks.append(ids[request_indices, adjusted_columns])
        return torch.cat(id_blocks, dim=-1)

    def _sp_shard_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Shard embedding token rows, optionally reducing vocabulary contributions."""
        # Each embedding element has one vocabulary owner, including FP8 bytes.
        output_dtype = embeddings.dtype
        if is_fp8(embeddings):
            embeddings = embeddings.view(torch.int8)
        if self.use_reduce_scatter:
            embeddings = sp_reduce_scatter(embeddings)
        else:
            embeddings = sp_shard(embeddings)
        return embeddings.view(output_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        """Return full embeddings or a token shard after combining vocabulary owners."""
        embedding = self.ngram_embedding
        if embedding.supports_prefetch:
            # Prefetch contains full tokens even when hidden states are sharded.
            embeddings = embedding.finalize_prefetch(total_tokens=input_ids.shape[0])
        elif isinstance(embedding, Qwen4ExpPLEHostStagedEmbedding):
            embeddings = embedding.staged_rows(input_ids.shape[0])
        else:
            ngram_ids = self.compute_ngram_ids(
                input_ids, query_start_loc, ngram_context
            )
            embeddings = embedding(ngram_ids).flatten(-2)
        if not self.use_sequence_parallel:
            return embeddings
        return self._sp_shard_embeddings(embeddings)

    def cpu_ngram_ids_fn(self):
        """A CPU-only ``compute_ngram_ids`` for host-side page prefetching."""
        cpu = copy_module_for_cpu_ids(self)
        return lambda ids, qsl, ctx: Qwen4ExpNGramEmbedding.compute_ngram_ids(
            cpu, ids, qsl, ctx
        )

    def start_prefetch(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> None:
        """Start the pinned lookup while the preceding decoder layer runs."""
        embedding = self.ngram_embedding
        if not embedding.supports_prefetch:
            return
        ngram_ids = self.compute_ngram_ids(
            input_ids,
            query_start_loc,
            ngram_context,
            output=self._prefetch_ids[: input_ids.numel()],
        )
        embedding.start_prefetch(ngram_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load hash buffers and checkpoint-split embedding rows."""
        persistent_buffers = {
            "layer_multipliers": self.layer_multipliers,
            "ngram_heads_offsets": self.ngram_heads_offsets,
            "ngram_heads_vocab_sizes": self.ngram_heads_vocab_sizes,
        }
        loaded: set[str] = set()
        regular_weights: list[tuple[str, torch.Tensor]] = []
        shard_prefix = "ngram_embedding.shard_"
        embedding = self.ngram_embedding
        method = getattr(embedding, "embedding_method", None)
        nvfp4_method = (
            method if isinstance(method, Qwen4ExpPLENvFp4EmbeddingMethod) else None
        )
        # NVFP4 tables split their block scales into shards like the rows.
        shard_parameters = ("weight", "weight_scale") if nvfp4_method else ("weight",)
        shard_size = (
            embedding.org_vocab_size + self.split_ngram_parts - 1
        ) // self.split_ngram_parts

        for name, loaded_weight in weights:
            leaf_name = name.rsplit(".", 1)[-1]
            if leaf_name.startswith("hashstats_") or leaf_name == "token_lookup":
                continue
            if name in persistent_buffers:
                buffer = persistent_buffers[name]
                if buffer.shape != loaded_weight.shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: expected "
                        f"{tuple(buffer.shape)}, got {tuple(loaded_weight.shape)}"
                    )
                buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
                loaded.add(name)
                continue
            if name.startswith(shard_prefix):
                shard_text, _, suffix = name[len(shard_prefix) :].partition(".")
                if not shard_text.isdigit() or suffix not in shard_parameters:
                    regular_weights.append((name, loaded_weight))
                    continue
                shard_index = int(shard_text)
                if shard_index >= self.split_ngram_parts:
                    raise ValueError(
                        f"PLE embedding shard index {shard_index} exceeds "
                        f"split_ngram_parts={self.split_ngram_parts}"
                    )
                checkpoint_start = shard_index * shard_size
                expected_rows = max(
                    0,
                    min(shard_size, embedding.org_vocab_size - checkpoint_start),
                )
                parameter = getattr(embedding, suffix)
                expected_shape = (expected_rows, parameter.shape[1])
                if tuple(loaded_weight.shape) != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for PLE embedding shard {shard_index} "
                        f"{suffix}: expected {expected_shape}, got "
                        f"{tuple(loaded_weight.shape)}"
                    )
                if isinstance(embedding, Qwen4ExpPLEPageableHostEmbedding):
                    # Rows are read in place from the checkpoint files; sample
                    # this shard so the mapping can be checked against it.
                    embedding.record_incoming_shard(checkpoint_start, loaded_weight)
                    loaded.add(f"ngram_embedding.{suffix}")
                    continue
                # A cast would silently reinterpret packed E2M1 bytes.
                if nvfp4_method is not None and loaded_weight.dtype != parameter.dtype:
                    raise ValueError(
                        f"NVFP4 PLE shard {shard_index} {suffix} requires "
                        f"{parameter.dtype}, got {loaded_weight.dtype}"
                    )
                if isinstance(embedding, Qwen4ExpPLEDiskOffloadEmbedding):
                    embedding.accept_checkpoint_shard(
                        shard_index, loaded_weight, shard_size, suffix
                    )
                else:
                    parameter.weight_loader(
                        parameter,
                        loaded_weight,
                        checkpoint_start=checkpoint_start,
                    )
                    if isinstance(embedding, Qwen4ExpPLEPoolEmbedding):
                        embedding.record_checkpoint_rows(
                            checkpoint_start, checkpoint_start + expected_rows
                        )
                loaded.add(f"ngram_embedding.{suffix}")
                continue
            if nvfp4_method is not None and name in (
                "ngram_embedding.weight",
                "ngram_embedding.weight_scale",
            ):
                raise ValueError(
                    f"NVFP4 PLE tables must be stored as {shard_prefix}<i>.weight "
                    f"and {shard_prefix}<i>.weight_scale shards, got unsharded {name}"
                )
            regular_weights.append((name, loaded_weight))

        if regular_weights:
            loaded.update(AutoWeightsLoader(self).load_weights(regular_weights))
            if isinstance(embedding, Qwen4ExpPLEPoolEmbedding):
                for name, _ in regular_weights:
                    if name == "ngram_embedding.weight":
                        embedding.record_checkpoint_rows(0, embedding.org_vocab_size)
        return loaded


def stage_host_rows(
    modules: list[tuple[Qwen4ExpNGramEmbedding, Qwen4ExpPLEHostStagedEmbedding]],
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
) -> None:
    """Stage host-side PLE rows for one step behind one stream sync.

    The ids hash this step's tokens, which the previous step samples on the
    GPU, so the host read has to wait for them.
    """
    num_tokens = input_ids.shape[0]
    for module, embedding in modules:
        ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
        embedding.copy_ids_to_host(ids)
    if input_ids.device.type != "cpu":
        with gpu_sync_allowed():
            torch.accelerator.current_stream().synchronize()
    for _, embedding in modules:
        embedding.stage_rows(num_tokens)


# Aiko Academy (port v0.35.0): follows upstream's stage_host_rows (named
# stage_checkpoint_rows on v0.34.0), as on v0.34.0.
def copy_module_for_cpu_ids(module: "Qwen4ExpNGramEmbedding"):
    """An object with CPU copies of the hash buffers ``compute_ngram_ids`` reads."""
    from types import SimpleNamespace

    return SimpleNamespace(
        layer_multipliers=module.layer_multipliers.cpu(),
        ngram_heads_vocab_sizes=module.ngram_heads_vocab_sizes.cpu(),
        ngram_heads_offsets=module.ngram_heads_offsets.cpu(),
        eos_token_id=module.eos_token_id,
        ngram_size=module.ngram_size,
        heads_per_ngram=module.heads_per_ngram,
        _shift_precompute=Qwen4ExpNGramEmbedding._shift_precompute,
        _shift_apply=Qwen4ExpNGramEmbedding._shift_apply,
    )
