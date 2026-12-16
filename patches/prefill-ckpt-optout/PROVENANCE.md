# Provenance: no internal prefill checkpoints (blazux 01731a10)

vLLM v0.33.0 and v0.34.0 take internal prefill checkpoints of the Mamba state (vllm#60050 and #61601): the scheduler
cuts a prefill on checkpoint positions, the GDN and PLE layers export their state there, and the prefix cache serves
those states. On this model a prefix-cache hit then no longer reproduces the cold greedy output (measured on
2026-11-04 and 2026-11-05 on v0.33.0, log of the harness). This overlay lets the global capability query
`get_mamba_prefill_checkpoint_alignment` return None under `VLLM_DGX_SPLIT_PREFILL=1`: no Mamba spec then declares a
checkpoint block, and the scheduler splits the prefill on block boundaries as on v0.32.0. Without the variable the
file behaves as upstream.

`serve.sh` mounts it, and sets the variable, when `PREFILL_CKPT_OPTOUT` is 1, its default since
v0.34.0; `0`, or any other value, leaves both out. It was off by default on the branch `v0.34-port`, for the B2 arm of
the v0.34.0 A-B-A of 2026-12-03.

## Sources

| item | value |
|---|---|
| repository | https://github.com/blazux/qwen3.8-Flash-DGX, commit `01731a10` (2026-11-15), "Add opt-in prefix-cache checkpoint workaround for vLLM 0.33", based on jtbrown6's investigation in blazux issue #73; Apache-2.0 (`LICENSE-blazux`, the same file as in the other blazux overlays; full text in `../../LICENSES/blazux-Apache-2.0.txt`) |
| `checkpoint-optout.patch` | `src/prefix_cache_boundaries/`, verbatim (git blob `3e73dbd9`) |
| base | `vllm/model_executor/layers/mamba/abstract.py` of `vllm/vllm-openai:v0.35.0`, sha256 `8ad9c25a` (`../../serve/image-base.sha`; `b0151395` on v0.34.0) |
| retrieved | 2026-12-03, by `git clone` of the repository on the Spark |

## File

`vllm-overlay/model_executor/layers/mamba/abstract.py` (sha256 in `../../MANIFEST.sha256`): the v0.35.0 file with
the opt-out of `checkpoint-optout.patch` carried by hand into `_get_mamba_checkpoint_alignment_info`, read by
`get_mamba_prefill_checkpoint_alignment` and `get_kv_cache_checkpoint_alignment` (vllm#70289 reworked the
interface). On v0.34.0 the file was `2e2a095b`: the patch applied by GNU `patch --fuzz=0` (hunk 2 at an offset of 8
lines; one import and four lines). blazux's `apply_patch.py` is not used: it accepts only the v0.33.0 source it
inspected (sha256 `08506d9d`), and the v0.34.0 file differs from it outside the patched function (ReplaySSM state
alignment).

## Review (2026-12-03)

The patch adds `import os` and one early return under an environment variable; no network, no shell. In v0.34.0 the
function is read by every consumer of the checkpoints: the GDN layer (`_exports_checkpoints`, which also gates its
checkpoint buffer), the PLE short conv (`get_kv_cache_spec`), the platform's block alignment (`or 1`), and the
scheduler and cache manager through the specs. The GDN state buffer that asserts an alignment is read only when a
checkpoint plan exists.

## Checks

| check | result |
|---|---|
| `tests/serve-print.sh` | the default print carries this mount and the variable; `PREFILL_CKPT_OPTOUT=0` removes them and nothing else; red on a `serve.sh` that drops the variable (2026-12-03) and on one that keeps the switch off by default (2026-12-06) |
| `tests/overlay-import.sh`, v0.34.0 image, CPU, no network | None under the variable, the layer walk without it |

blazux measured on GX10 at 500K with YaRN (their protocol): solo cached outputs equal to cold ones up to 450K;
concurrent waves still differed, fresh controls included. Our criterion compares solo replays.

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`; a replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).
