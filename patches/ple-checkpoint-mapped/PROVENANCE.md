# Provenance: per-layer embeddings read in place from the checkpoint

What makes the model fit one 128 GB Spark: with `--engram-config '{"checkpoint_mapped": true}'`, the per-layer
embedding (PLE) table (51.2 GB, 129 tensors of `model-fp8-mtp-ple.safetensors`, which also holds the 2.5 GB MTP
layer) is memory-mapped read-only from the checkpoint and gathered
on demand, instead of being copied to host memory. The rows a step needs are first passed to
`madvise(MADV_WILLNEED)`, which queues all their reads at once.

## Sources

| item | value |
|---|---|
| upstream PR | vllm-project/vllm#58439 by Jürgen Schmied (@jschmied), "[Qwen4Exp] Checkpoint-mapped PLE storage for unified-memory GPUs (DGX Spark)", open; files taken at the PR head `047fc1ce` (2026-10-13, after a merge of main) |
| prefetch | commit `b2cc913b6e69` by Mike Waychison (@waych), "[Qwen4Exp] Checkpoint-mapped PLE: queue a step's page reads with MADV_WILLNEED", in jschmied/vllm#4 ("PLE prefetch MADV_WILLNEED + layer ahead") |
| licence | Apache-2.0 (vLLM and its fork jschmied/vllm) |

## Files

| file | origin |
|---|---|
| `vllm-overlay/vllm/models/qwen4_exp/nvidia/ple_pageable.py` | PR head `047fc1ce`, plus commit `b2cc913` (new file of the PR, unchanged since `6af74baa5daa`) |
| `vllm-overlay/vllm/models/qwen4_exp/nvidia/model_state.py` | PR head `047fc1ce` |
| `vllm-overlay/vllm/models/qwen4_exp/nvidia/ngram_embedding.py` | PR head `047fc1ce` |
| `vllm-overlay/vllm/models/qwen4_exp/common/ngram_embedding.py` | PR head `047fc1ce` |
| `vllm-overlay/vllm/config/engram.py` | PR head `047fc1ce` |
| `pr-58439.diff` | the PR diff as retrieved on 2026-10-07 |
| `willneed-jschmied-b2cc913.diff` | commit `b2cc913` as a diff (the file name says where it was found, not who wrote it) |

Checked on 2026-10-18: a three-way merge of each PR file onto vLLM v0.32.0 (`git merge-file`, common base `fe341a53`,
the merge base of the PR head and the v0.32.0 tag) is clean and gives the PR file unchanged: the PR head, which
merged main on 2026-10-13, already carries what v0.32.0 changed in these files. On v0.31.0 the overlay used the PR
head of 2026-10-07 (`6af74baa5daa`) and a merge of two files. Image hashes of the files the overlay replaces:
`../../serve/image-base.sha` (`ple_pageable.py` is new and absent from the image). sha256: `../../MANIFEST.sha256`.

## Review (2026-10-07)

`ple_pageable.py`: read-only mmap and a Triton gather; no network, no shell, no `eval`.

## Port to vLLM v0.33.0 (branch `v0.33-port`, 2026-11-04)

On this branch the overlay targets `vllm/vllm-openai:v0.33.0` (digest `sha256:d825baf9...`, tag commit `4ba787ec99`, the same as v0.33.0rc3); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.32.0 base to overlay) replayed on the v0.33.0 file by GNU `patch --fuzz=0`; every file was also merged by `git merge-file` (base v0.32.0) as a second port. Image hashes of the v0.33.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.33.0 image, CPU, no network: `tests/overlay-import.sh`, 40 OK, 0 FAIL (2026-11-04, 17:58 UTC).

vllm#58439 has no head newer than `047fc1ce` (read on 2026-11-04), so the PR files could not be taken again: the
port is ours. vLLM v0.33.0 brought packed NVFP4 PLE (vllm#56273) into the four PR files.

| file | v0.33.0 base | how | overlay |
|---|---|---|---|
| `config/engram.py` | `c9247c5b` | fuzz 0, five hunks, three offsets | `8b750b37` |
| `nvidia/model_state.py` | `a5b062d0`, unchanged | as is | `2b49a871` |
| `common/ngram_embedding.py` | `ef031950` (+255/-44) | hunk 1 (`process_weights_after_loading` on the base method) conflicts only by adjacency with the new `lookup_dtype` and `lookup_from_pinned`: both kept; hunks 2 to 4 at fuzz 0 | `3d00824b` |
| `nvidia/ngram_embedding.py` | `8442e161` (+41/-15) | hand port of hunks 3 and 6, below | `34478044` |
| `nvidia/ple_pageable.py` | absent from the image | unchanged; its imports exist in v0.33.0 | `03ad33c6` |

- Hunk 3 (the `Qwen4ExpPLEPageableHostEmbedding` class and `resolve_checkpoint_files`) failed only on its context, the
  new `Qwen4ExpPLENvFp4EmbeddingMethod` entry of `__all__`: its added lines are taken verbatim from the reject.
- Hunk 6 (`record_incoming_shard`) goes into the shard loop that vllm#56273 generalised to
  `parameter = getattr(embedding, suffix)`, after the shape check and before the NVFP4 dtype check, with
  `loaded.add(f"ngram_embedding.{suffix}")` as upstream writes it.
- Added by Aiko Academy: the mapped class refuses an NVFP4 PLE method (`NotImplementedError`). The mapped gather copies
  raw rows of `embedding_dim` values; packed NVFP4 rows need a decode it does not have. The checkpoint of this recipe
  holds an FP8 PLE table.
- The pinned-host class that the mapped class inherits keeps the same methods in v0.33.0. Its lookup now asks the
  embedding method for the row dtype (`lookup_dtype`), which is the weight dtype for FP8 and BF16, the dtype the
  mapped class allocates. The attribute it skips (`_uva_weight`) is only used in the methods it overrides.


## Port to vLLM v0.34.0 (branch `v0.34-port`, 2026-12-03)

On this branch the overlay targets `vllm/vllm-openai:v0.34.0` (digest `sha256:20fdb089...`, tag commit `62d4bc3c7e`); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.33.0 base to the overlay of the v0.33.0 port) replayed on the v0.34.0 file by GNU `patch --fuzz=0`; the same replay on the v0.33.0 bases gave the 26 files of that port back, byte for byte. The v0.34.0 bases extracted from the image equal the files of the GitHub tag; their hashes are in `../../serve/image-base.sha`. Imports and checks in the v0.34.0 image, CPU, no network: `tests/overlay-import.sh`, 47 OK, 0 FAIL (2026-12-03, 08:56 UTC).

vllm#58439 still has no head newer than `047fc1ce` (read on 2026-12-03): the port is ours again. vLLM v0.34.0 brought
PLE disk offload (vllm#59958, merged 2026-10-30, `--engram-config '{"disk_offload": true}'`) into the same four files:
a `Qwen4ExpPLEDiskOffloadEmbedding` that reads the rows of each step with `preadv` into pinned host buffers and copies
them to fixed device buffers after a stream sync. The mapped storage of this overlay stays as it was; the port puts
the two side by side.

| file | v0.34.0 base | how | overlay |
|---|---|---|---|
| `config/engram.py` | `86bd0c8a` | hunks 1 to 3 at fuzz 0; hunk 4 by hand, below | `b10e7714` |
| `common/ngram_embedding.py` | `0b06fffe` | hunks 3 and 4 at fuzz 0; hunk 1 merged into upstream's new method; hunk 2 is upstream | `d476d048` |
| `nvidia/model_state.py` | `2f82dd67` | hunk 1 at fuzz 2, then one import block; hunk 2 at fuzz 0; hunk 3 by hand | `5523d770` |
| `nvidia/ngram_embedding.py` | `ff487547` | hunks 2, 5 and 6 at fuzz 0; hunks 1, 3, 4 and 7 by hand | `e3ed12ed` |
| `nvidia/ple_pageable.py` | absent from the image | unchanged; its imports exist in v0.34.0 | `03ad33c6` |

- `config/engram.py`: our architecture and CUDA checks follow upstream's `disk_offload` check in
  `verify_model_config`; `dp_shared_memory` stays off under `checkpoint_mapped`. Added by Aiko Academy:
  `checkpoint_mapped` with `disk_offload` is refused, since one table cannot be served both ways.
- `common/ngram_embedding.py`: v0.34.0 adds `process_weights_after_loading` to `Qwen4ExpPLEEmbeddingMethod`, the class
  where our hunk 1 adds one. As GNU patch writes it, the file holds two definitions and the second, upstream's,
  silently replaces ours: the mapped table would never be bound after loading. One method now runs upstream's
  `bind_file_shards()`, then our `bind_storage_after_loading()`. The FP8 method's call to its parent (our hunk 2) is
  upstream since v0.34.0. The import witness calls the method on a stub layer; on the raw patch output it is red
  (46 OK, 1 FAIL).
- `nvidia/model_state.py`: upstream now computes `ngram_context` once and stages the disk-offload rows; our page
  prefetcher runs after it on the same context. `self.model`, `self.max_num_tokens` and `self.max_num_reqs` still come
  from the base model state.
- `nvidia/ngram_embedding.py`: the mapped class and `resolve_checkpoint_files` sit after upstream's disk-offload
  class, verbatim from the v0.33.0 port; the class choice reads `checkpoint_mapped` first, then `disk_offload`,
  `cpu_offload`, device; `regex` and `eager_break_during_capture` are imported next to upstream's `mmap` and `os`;
  `copy_module_for_cpu_ids` follows upstream's `stage_checkpoint_rows`. Hunk 6 (`record_incoming_shard`) lands before
  upstream's disk-offload branch of the shard loop and returns first, as on v0.33.0.

The A-B-A reads the binding in the startup log (`Mapped PLE table of layer ... in place`, one line per PLE layer) and
the cost in the KV pool, the first token after a restart and the probe.

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`; a replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).
