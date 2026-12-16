# Provenance: the MTP drafter skips non-MTP tensors before reading them (blazux patch 18)

The MTP drafter is loaded as a second model from the same checkpoint. Its loader walks every tensor of the 11 files
and its `load_weights` keeps only the ones `_remap_mtp_weight_name` maps; the others are created, then discarded.
vLLM's safetensors iterator already asks `weight_utils.should_skip_weight(name, ...)` before it reads a tensor. This
patch puts an optional keep-filter in front of that function, and the drafter's `load_weights` sets it to its own
name function while it loads. The kept names are exactly the drafter's. `VLLM_MTP_NAME_PREFILTER=0` turns it off.

## Sources

| item | value |
|---|---|
| repository | https://github.com/blazux/qwen3.8-Flash-DGX, commit `17b025f8` (2026-11-04), Apache-2.0 (`LICENSE-blazux`, abbreviated, as published; full text in `../../LICENSES/blazux-Apache-2.0.txt`) |
| `patch_mtp_name_prefilter.py` | blazux, `src/`, verbatim (git blob `32d14c4b`) |
| `test_mtp_prefilter_cpu.py` | blazux, `src/`, verbatim (git blob `6ad41bc8`) |
| retrieved | 2026-11-04, files only, through the GitHub API |

## Where it lands

The script edits two files once. It was played on 2026-11-04 in a throwaway container of `vllm/vllm-openai:v0.33.0`
without network, on copies of our two v0.33.0 overlay files; nothing here runs it at serving time.

| mounted file | overlay | change |
|---|---|---|
| `model_executor/model_loader/weight_utils.py` | `vllm-overlay/` of this folder, mounted by `serve.sh` since v0.34.0 (`../weight-prefault/` before) | keep-filter `should_skip_weight` and the `qwen38_keep_only` context manager appended after vllm#58868 |
| `models/qwen4_exp/nvidia/mtp.py` | `../draft-nvfp4-head/` | the drafter's `return loader.load_weights(remap_weight_names(), mapper=mapper)` wrapped in `qwen38_keep_only`; an `import os` above `_remap_mtp_weight_name` |

## Review (2026-11-04)

- No network, no `subprocess`, no `eval` or `exec`. The script reads and writes the two files only, asserts each
  hook point (one `should_skip_weight` import, at least two calls, exactly one drafter `return`) and parses both
  results with `ast`.
- The filter is a module global, set only inside the drafter's `load_weights` and restored in a `finally`. It is
  bypassed when the drafter has secondary weight sources.

## Checks

| check | result |
|---|---|
| `test_mtp_prefilter_cpu.py` on our converted checkpoint, v0.33.0 image, CPU, no network (2026-11-04, 18:14:56 UTC) | 3 103 of 299 845 tensors kept, the drafter's exact set; 296 742 skipped before reading; filter off after the block |
| `tests/overlay-import.sh` (17:58 UTC) | both modules import; 26 copy sites still go through `copy_weight_` |


## Port to vLLM v0.34.0 (branch `v0.34-port`, 2026-12-03)

On this branch the overlay targets `vllm/vllm-openai:v0.34.0` (digest `sha256:20fdb089...`, tag commit `62d4bc3c7e`); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.33.0 base to the overlay of the v0.33.0 port) replayed on the v0.34.0 file by GNU `patch --fuzz=0`; the same replay on the v0.33.0 bases gave the 26 files of that port back, byte for byte. The v0.34.0 bases extracted from the image equal the files of the GitHub tag; their hashes are in `../../serve/image-base.sha`. Imports and checks in the v0.34.0 image, CPU, no network: `tests/overlay-import.sh`, 47 OK, 0 FAIL (2026-12-03, 08:56 UTC).

vLLM v0.34.0 ships vllm#58868 (`copy_weight_`), so `../weight-prefault/` is retired on this branch and this overlay
now carries `weight_utils.py` itself: the v0.34.0 file (sha256 `b29c151f`) plus blazux's patch 18, played by
`patch_mtp_name_prefilter.py` (its asserts found their hook points: one `should_skip_weight` import, at least two
calls). `serve.sh` mounts `vllm-overlay/model_executor/model_loader/weight_utils.py` (sha256 `05e909b2`). The
drafter's `mtp.py`: see `../draft-nvfp4-head/`.

| check | result |
|---|---|
| `test_mtp_prefilter_cpu.py` on our converted checkpoint, v0.34.0 image, CPU, no network (2026-12-03, 09:02 UTC) | 3 103 of 299 845 tensors kept, the drafter's exact set; 296 742 skipped before reading; filter off after the block |
| `tests/overlay-import.sh` (08:56 UTC) | the module imports; the 26 copy sites of the shared loaders go through upstream's `copy_weight_` |

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`; a replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).
