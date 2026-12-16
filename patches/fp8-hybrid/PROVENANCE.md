# Provenance: dense layers in block FP8

The NVIDIA checkpoint keeps its dense layers (attention projections, shared experts, linear-attention
projections) in BF16. This patch serves them in FP8 e4m3 with 128x128 block scales: the 300 converted tensors weigh
5.4 GiB in BF16 and 2.7 GiB in FP8, so about 2.7 GiB fewer bytes are read per decoding step. The experts stay NVFP4, the target `lm_head` stays BF16.

## Source

| item | value |
|---|---|
| repository | https://github.com/blazux/qwen3.8-Flash-DGX |
| commit | `7d0798e8c3aaacee8c72afb302aa4247fe4277a7` (2026-10-09) |
| licence | Apache-2.0: `LICENSE-blazux` as published (abbreviated, so GitHub shows NOASSERTION); full text with its copyright line in `../../LICENSES/blazux-Apache-2.0.txt` |
| origin of `fp8_convert.py` | its own header: Saren-Arterius/qwen3.8-Flash-DGX-AutoRound, `tools/fp8_convert.py`, by @Saren-Arterius, Apache-2.0 |
| retrieved | 2026-10-12, files only, through the GitHub API |

## Files

| file | origin | role |
|---|---|---|
| `vllm_fp8_hybrid_modelopt.py` | blazux, `src/`, verbatim | under `VLLM_FP8_HYBRID=1`, sends to vLLM's block `Fp8Config` every `LinearBase` whose checkpoint weight is F8_E4M3 with a `weight_scale_inv` |
| `fp8_convert.py` | blazux, `tools/`, verbatim | target regex and `block_quant` (e4m3, fp32 scale, relative error asserted below 0.10). Its `main()` is not called: it loads a whole shard in memory |
| `vllm-overlay/model_executor/layers/quantization/modelopt.py` | `modelopt.py` of `vllm/vllm-openai:v0.35.0` (`serve/image-base.sha`) plus the three lines that blazux's Dockerfile adds (replayed on each port; on v0.35.0 by `git merge-file`, clean) | imports and applies the shim; without `VLLM_FP8_HYBRID=1`, it does nothing. A modified file of vLLM (Apache-2.0) |
| `convertir_denses_fp8.py` | Aiko Academy, Apache-2.0 | streaming conversion: one tensor in memory at a time, output header computed first, untouched files hard-linked, index rewritten as a real copy; `verifier` and `etat-source` sub-commands (French messages) |
| `LICENSE-blazux` | blazux | licence, as published |

sha256 of every file: `../../MANIFEST.sha256`.

## What was adapted

- Conversion: streamed instead of `load_file`, so it runs beside a serving model (6 GB container).
- Hook: the patched `modelopt.py` is mounted read-only on the image instead of rebuilding the image.
- Layout: a flat directory with hard links instead of the symbolic links of the Hugging Face cache.
- blazux's hook on `qsa.py` is not used: for `modelopt_mixed`, `without_modelopt_fp4` returns the configuration
  unchanged and the shim in `modelopt.py` already sees it.

## Review (2026-10-12)

- No network, no `subprocess`, no `eval` or `exec`, no write outside the output directory, in either third-party
  file. The shim only reads safetensors headers of the model directory.
- Hook points present in v0.31.0, and again in v0.32.0 (2026-10-18): `ModelOptMixedPrecisionConfig`, `apply_vllm_mapper`, `get_quant_method`,
  `get_safetensors_params_metadata`, `WeightsMapper.apply_list`, `Fp8Config(weight_block_size=...)`. Fused modules
  `in_proj_qkvz`, `qkv_proj`, `gate_up_proj`: all their members are converted.
- The 1 536 `weight_scale_inv` already present (FP8 experts of the MTP drafter) belong to `RoutedExperts`; the shim
  only intercepts `LinearBase`, so the drafter keeps its path.

## vLLM v0.32.0: the indexer projection

v0.32.0 merges the QSA indexer projection (`indexer.index_qk_proj`) with q, k and v in one GEMM (vllm-project/vllm#59533)
and lists it among the members of `qkv_proj`. The converted checkpoint holds q, k and v in block FP8 and the indexer
projection in BF16: the shim, which sends a fused module to FP8 only when all its members are FP8 in the checkpoint,
would have left the merged module in BF16 over FP8 weights. The `qsa.py` overlay keeps the indexer projection apart
under `VLLM_FP8_HYBRID=1` (the path vLLM already takes with LoRA) and removes it from the members of `qkv_proj` for
that configuration. Read back at start-up on 2026-10-18: 192 modules sent to FP8, as on v0.31.0.

## Witness

`tests/convert-dense-fp8-synthetic.sh`: on a synthetic checkpoint, the streaming converter gives the same tensors,
bit for bit, as `fp8_convert.py` applied in place; `verifier` is green on a sound output and red when one byte of an
untouched tensor is flipped.

## Port to vLLM v0.33.0 (branch `v0.33-port`, 2026-11-04)

On this branch the overlay targets `vllm/vllm-openai:v0.33.0` (digest `sha256:d825baf9...`, tag commit `4ba787ec99`, the same as v0.33.0rc3); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.32.0 base to overlay) replayed on the v0.33.0 file by GNU `patch --fuzz=0`; every file was also merged by `git merge-file` (base v0.32.0) as a second port. Image hashes of the v0.33.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.33.0 image, CPU, no network: `tests/overlay-import.sh`, 40 OK, 0 FAIL (2026-11-04, 17:58 UTC).

| file | v0.33.0 base | how | overlay |
|---|---|---|---|
| `modelopt.py` | `e76a666b` (+69/-29) | fuzz 0 (blazux's three lines, one offset) | `4d679ccb` |
| `qsa.py` | `7254b2f0` (+16/-7) | hunks 1 to 3 at fuzz 0; hunk 4 at fuzz 2, reviewed: the line it changes (`fuse_indexer_projection = ... and not _fp8_hybrid()`) is unchanged upstream, only the line above it changed (the fused QSA prepare is now gated on sm_89); the merge is clean and equal | `3feb9078` |

v0.33.0 still lists `indexer.index_qk_proj` among the members of `qkv_proj` (`model.py`), so the indexer projection
is still kept apart under `VLLM_FP8_HYBRID=1`; the import witness checks it.


## Port to vLLM v0.34.0 (branch `v0.34-port`, 2026-12-03)

On this branch the overlay targets `vllm/vllm-openai:v0.34.0` (digest `sha256:20fdb089...`, tag commit `62d4bc3c7e`); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.33.0 base to the overlay of the v0.33.0 port) replayed on the v0.34.0 file by GNU `patch --fuzz=0`; the same replay on the v0.33.0 bases gave the 26 files of that port back, byte for byte. The v0.34.0 bases extracted from the image equal the files of the GitHub tag; their hashes are in `../../serve/image-base.sha`. Imports and checks in the v0.34.0 image, CPU, no network: `tests/overlay-import.sh`, 47 OK, 0 FAIL (2026-12-03, 08:56 UTC).

| file | v0.34.0 base | how | overlay |
|---|---|---|---|
| `modelopt.py` | `2e46ff1b` | fuzz 0 (blazux's three lines) | `531239a5` |
| `qsa.py` | `130488cf` | hunks 1 and 3 applied, hunk 3 then removed; hunks 2 and 4 by hand (below) | `89237bfe` |

v0.34.0 reworked `qsa.py`: its own attention backend in place of the FlashAttention subclass, the QSA top-k buffer
shared between layers (vllm#65619), and a new rule for the indexer projection. `model.py` no longer lists
`indexer.index_qk_proj` among the members of `qkv_proj`, and `Qwen4ExpQSAAttention` fuses it only when its quant
method has the type of the q, k and v one. For this overlay:

- hunk 3 (drop the indexer from the packed members under `VLLM_FP8_HYBRID=1`) can no longer match anything: removed;
- hunk 2 (`_fp8_hybrid()`) sits after the new imports, unchanged;
- hunk 4: the explicit `and not _fp8_hybrid()` gate is kept, in front of the new condition. By our reading, with this
  checkpoint (q, k, v in block FP8, the indexer projection in BF16) upstream would not fuse either; the gate keeps the
  decision independent of how the two quant methods compare, as on v0.32.0 and v0.33.0.

The import witness checks the gate under `VLLM_FP8_HYBRID=1`. The startup log of the A-B-A reads the number of modules
sent to FP8 (192 on v0.32.0).

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`; a replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).

The `qsa.py` overlay is retired on this port and has left the tree: the v0.35.0 image's own `qsa.py` keeps the
indexer projection apart, and our v0.34.0 overlay would import a name (`FullAttentionSpec`) the interface renamed.
`serve.sh` no longer mounts it; `tests/overlay-import.sh` checks the property on the image's own file, and
`serve/verify.sh` checks that no `qsa.py` overlay is mounted.
