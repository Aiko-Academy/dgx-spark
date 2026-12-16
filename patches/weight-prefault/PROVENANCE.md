# Provenance: checkpoint pages touched before each copy to the GPU

On the GB10, an integrated GPU, the shared weight loaders of vLLM v0.32.0 copy each checkpoint tensor to the GPU with
`param.copy_(loaded_weight)` straight from the safetensors mapping. The page faults then happen inside the driver
copy, several times slower than on the CPU (vllm-project/vllm#58726). This overlay was vllm-project/vllm#58868 by
@Willian-Zhang applied to v0.32.0: `copy_weight_()` in `model_executor/utils.py` touches one byte per page of a
contiguous CPU source of the same dtype, on an integrated GPU only, then copies; the 26 copy sites of the shared
loaders called it. It is retired since v0.34.0, which ships the change (below).

## Sources

| item | value |
|---|---|
| pull request | vllm-project/vllm#58868 (merged on `main` on 2026-11-03, after this overlay was made), head `f66f2108` |
| base files | six files of the v0.32.0 image (listed in `serve/image-base.sha` until v0.34.0: their v0.32.0 sha256, then their v0.33.0 ones from the v0.33.0 port), Apache-2.0, vLLM contributors |
| change | the diff of the pull request; in `routed_experts.py` one context line of `main` is absent from v0.32.0 (an import of `quantization.online.moe_base`), and the eight copy sites are the same |
| gate | `current_platform.is_integrated_gpu()`, that is `torch.cuda.get_device_properties(i).is_integrated`, which v0.32.0 already reads for the GB10 memory |
| not covered | model-specific loaders and copies from GPU to GPU keep a plain `copy_()` |
| licence | Apache-2.0 |

## Checks

| check | result |
|---|---|
| imports in the v0.32.0 image, CPU, no network (2026-10-20, 19:18) | the six modules and the Qwen4Exp model import; 26 copy sites; byte-exact copy |
| A-B-A on our server (2026-10-20, 19:20 to 19:58): restart order to first completion | 254 s with the overlay, 738 s for the default restarted right after |
| main weight load, `Loading weights took` in the container logs | 51.5 s with the overlay, 466.7 s without; drafter 33.8 s against 70.6 s; 73.78 GiB loaded in both |
| greedy probe | the same texts and the same MTP acceptance in the three arms; KV pool within the gap of the two default arms |

The six overlay files left the tree on v0.34.0 (`a7c56f8`); their sha256 are in the `MANIFEST.sha256` of `a7c56f8^`.

## Port to vLLM v0.33.0 (branch `v0.33-port`, 2026-11-04)

On this branch the overlay targets `vllm/vllm-openai:v0.33.0` (digest `sha256:d825baf9...`, tag commit `4ba787ec99`, the same as v0.33.0rc3); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.32.0 base to overlay) replayed on the v0.33.0 file by GNU `patch --fuzz=0`; every file was also merged by `git merge-file` (base v0.32.0) as a second port. Image hashes of the v0.33.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.33.0 image, CPU, no network: `tests/overlay-import.sh`, 40 OK, 0 FAIL (2026-11-04, 17:58 UTC).

vllm#58868 was merged on `main` on 2026-11-03, after the v0.33.0 branch point, and not cherry-picked: v0.33.0 has no
`copy_weight_`, so the overlay is still needed.

| file | v0.33.0 base | how | overlay |
|---|---|---|---|
| `parameter.py` | `1a4bbd74`, unchanged | as is | `a9b89e36` |
| `layers/linear.py` | `d4b97d85` | fuzz 0, nine offsets | `9956f92f` |
| `layers/vocab_parallel_embedding.py` | `0a25685b` | fuzz 0 | `944aa012` |
| `model_loader/weight_utils.py` | `d6015230` | fuzz 0, two offsets; then blazux's patch 18 appended (`../mtp-name-prefilter/`) | `aad441b4` |
| `model_executor/utils.py` | `925ac2b6` | fuzz 0 | `a7b3c033` |
| `fused_moe/routed_experts.py` | `31e77226` | hunk 6 at fuzz 1, reviewed: v0.33.0 added the online-MoE requantisation block (and the `online.moe_base` import the v0.32.0 port noted as missing) right after it; its two copy sites are unchanged lines. The merge is clean and equal | `9c34d7bd` |

In the v0.33.0 image: 26 copy sites go through `copy_weight_`, which copies byte for byte.


## Retired on vLLM v0.34.0 (branch `v0.34-port`, 2026-12-03)

vllm#58868 was merged on 2026-11-03 and is part of vLLM v0.34.0 (`vllm/vllm-openai:v0.34.0`, digest
`sha256:20fdb089...`): `copy_weight_` is in `model_executor/utils.py`, and the shared loaders route their copies
through it (26 call sites in the five loader files, the same count as this overlay; the upstream version also skips
sources of at most one element). Our change replayed on the v0.34.0 files reported hunks as already applied in three
of them. The six overlay files are removed from this branch and `serve.sh` no longer mounts them; `weight_utils.py`,
which also carried blazux's patch 18, is mounted from `../mtp-name-prefilter/`. The A-B-A of this branch reads the
effect in the restart time and the `Loading weights took` lines of the startup log.

## vLLM v0.35.0 (2026-12-09)

Nothing to port: retired since v0.34.0 (above). In the v0.35.0 image, `tests/overlay-import.sh` checks that the 26
copy sites of the shared loaders go through upstream's `copy_weight_`, and that it copies byte for byte.
