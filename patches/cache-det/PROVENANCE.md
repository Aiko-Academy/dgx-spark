# Provenance: repaired prefix cache and deterministic QSA top-k

Two defects of vLLM v0.31.0 on this model, both fixed by third-party code mounted on the image:

| defect | cause |
|---|---|
| prefix cache enabled but never hit | `EngineCore` overwrites `cache_config.block_size` with the smallest block of the KV groups (8 tokens with MTP 2); the scheduler and the worker take it for the Mamba block. States almost never fall on a boundary, and a hit would restore a null state. |
| greedy decoding not reproducible on long prompts | `persistent_topk` of the QSA sparse attention is not deterministic on GB10 and can drop candidates (vllm-project/vllm#51782) |

## Sources

| item | value |
|---|---|
| blazux | https://github.com/blazux/qwen3.8-Flash-DGX, commit `7d0798e8c3aaacee8c72afb302aa4247fe4277a7` (2026-10-09), Apache-2.0 (`LICENSE-blazux`, abbreviated; full text in `../../LICENSES/blazux-Apache-2.0.txt`) |
| Jürgen Schmied (jschmied) | https://github.com/jschmied/qwen38-flash-next-gb10, commit `e0ef69d4f5575dad00d34e05479eaf4c6547bace` (2026-09-07), Apache-2.0 (`LICENSE-jschmied`); the kernel is proposed upstream as vllm-project/vllm#55122 (open) |
| retrieved | 2026-10-13, files only; the five kernel files give the hashes that blazux's Dockerfile pins |

## Files

| file | origin | role |
|---|---|---|
| `patch_mamba_block_size.py` | blazux, `src/`, verbatim | two lines: the worker divides by `mamba_block_size`, the scheduler takes its own `block_size` (least common multiple of the groups) |
| `patch_qsadet.py` | blazux, `src/`, verbatim | in `ops/qsa_indexer.py::_topk`, under `VLLM_QSA_DET_TOPK=1`, loads `_C_det.so` and calls its `persistent_topk`; inert without the variable |
| `kernel-det/*` | jschmied, `patches/kernel-det/`, verbatim | deterministic kernel and its build (`torch.utils.cpp_extension.load`, sm_121a). `persistent_topk.cuh` carries its own attribution comments to sglang and flashinfer |
| `vllm-overlay/v1/core/sched/scheduler.py` | image `vllm/vllm-openai:v0.35.0` + the scheduler half of `patch_mamba_block_size.py` (one line, carried by hand on v0.35.0) | mounted read-only; a modified file of vLLM (Apache-2.0) |
| `vllm-overlay/models/qwen4_exp/nvidia/ops/qsa_indexer.py` | image + `patch_qsadet.py` (the file is the same in v0.31.0 and v0.32.0) | mounted read-only; a modified file of vLLM |
| `_C_det.so` | built on the Spark by `serve/prepare.sh kernel`, not versioned | built twice on 2026-10-18, in the v0.31.0 and the v0.32.0 images, with the same sha256 (`ad33bf46...`); the witness is the op `torch.ops._C_det.persistent_topk` resolved at the end of the build |

vLLM v0.32.0 fixed the worker half of the prefix-cache defect itself (vllm-project/vllm#55601: the state slot is
seeded with `mamba_block_size`), so `mamba_hybrid.py` is no longer mounted. The scheduler still computes the last
cacheable position with `cache_config.block_size`, the smallest block of the KV groups: its half of the fix stays.
Witness after the change: `bench/prefix_cache.py` (`results/`). Image hashes before the hooks: `../../serve/image-base.sha`. sha256 of every file here: `../../MANIFEST.sha256`.

## Review (2026-10-13)

- No network, no `subprocess`, no `eval` or `exec` in the two hooks; each fails by assertion if its hook point is
  missing or appears twice. The only URLs of the kernel are attribution comments.
- Diff against the image: one line in `scheduler.py`, two in `mamba_hybrid.py`, one block gated by an environment
  variable in `qsa_indexer.py`.
- The build runs in a container without network, CPU only, capped at 6 GB.

## What blazux measured (inspiration, not our measurement)

Time to first token from 14 s to 1.4 s on a repeated 20 000-token prefix, cold and cached outputs identical to the
bit; deterministic top-k 4/4 stable. Our own witness is `bench/prefix_cache.py` (results in `results/`).

## Port to vLLM v0.33.0 (branch `v0.33-port`, 2026-11-04)

On this branch the overlay targets `vllm/vllm-openai:v0.33.0` (digest `sha256:d825baf9...`, tag commit `4ba787ec99`, the same as v0.33.0rc3); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.32.0 base to overlay) replayed on the v0.33.0 file by GNU `patch --fuzz=0`; every file was also merged by `git merge-file` (base v0.32.0) as a second port. Image hashes of the v0.33.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.33.0 image, CPU, no network: `tests/overlay-import.sh`, 40 OK, 0 FAIL (2026-11-04, 17:58 UTC).

| file | v0.33.0 base | how | overlay |
|---|---|---|---|
| `scheduler.py` | `d76cc222` (+394/-47 from v0.32.0) | fuzz 0, one offset; the merge gives the same file | `f5f02836` |
| `ops/qsa_indexer.py` | `8ee08454` (+2/-1) | fuzz 0, one offset; same | `f6de6911` |
| `_C_det.so` | built against torch 2.14.0 | `serve/prepare.sh kernel` in the v0.33.0 image, 2026-11-04 17:58 UTC: sha256 `87517920...` (the v0.32.0 build is `ad33bf46...`); op `torch.ops._C_det.persistent_topk` resolved | not versioned |


## Port to vLLM v0.34.0 (branch `v0.34-port`, 2026-12-03)

On this branch the overlay targets `vllm/vllm-openai:v0.34.0` (digest `sha256:20fdb089...`, tag commit `62d4bc3c7e`); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.33.0 base to the overlay of the v0.33.0 port) replayed on the v0.34.0 file by GNU `patch --fuzz=0`; the same replay on the v0.33.0 bases gave the 26 files of that port back, byte for byte. The v0.34.0 bases extracted from the image equal the files of the GitHub tag; their hashes are in `../../serve/image-base.sha`. Imports and checks in the v0.34.0 image, CPU, no network: `tests/overlay-import.sh`, 47 OK, 0 FAIL (2026-12-03, 08:56 UTC).

| file | v0.34.0 base | how | overlay |
|---|---|---|---|
| `scheduler.py` | `8f5bd5d0` | fuzz 0 | `8275370e` |
| `ops/qsa_indexer.py` | `3a965fb7` | fuzz 2, reviewed: v0.34.0 adds one condition above the hunk (`and not current_platform.is_device_capability_family(110)` in `use_cooperative_topk`), the hunk lands after it, and the `topk_op(...)` call is unchanged | `c92940e4` |
| `_C_det.so` | torch 2.14.0, as in v0.33.0 | the v0.33.0 build (`87517920...`) loads in the v0.34.0 image and resolves `torch.ops._C_det.persistent_topk` (2026-12-03, 09:02 UTC); not rebuilt | not versioned |

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`, except `scheduler.py`: its one line carried by hand
keeps the comment of blazux's hook and no marker. A replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).
