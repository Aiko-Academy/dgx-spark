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
| `model_executor/model_loader/weight_utils.py` | `../weight-prefault/` | keep-filter `should_skip_weight` and the `qwen38_keep_only` context manager appended after vllm#58868 |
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
