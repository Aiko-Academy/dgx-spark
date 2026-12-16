# Provenance: NVFP4 rows of the reduced draft head

The served `mtp.py`. It is the image's `mtp.py` with blazux's reduced-vocabulary hook
(`../draft-vocab/patch_mtp_draft_vocab.py`) plus one step: under `VLLM_MTP_DRAFT_NVFP4=1`, the 65 536 rows of the
draft head are quantized to NVFP4 and multiplied on Marlin W4A16, about 230 MiB fewer bytes per draft pass. The
target `lm_head` stays BF16, so the target's outputs do not change.

## File

| file | base | addition | origin of the idea and of the code |
|---|---|---|---|
| `vllm-overlay/models/qwen4_exp/nvidia/mtp.py` | image `mtp.py` of v0.35.0 plus blazux's hook and patch 18 (our v0.34.0 file replayed by `git merge-file`, clean) | NVFP4 rows on Marlin (`VLLM_MTP_DRAFT_NVFP4=1`); an FP8-head path (`VLLM_MTP_DRAFT_HEAD_CKPT`) that this recipe does not use | NVFP4 quantization taken from vllm-project/vllm#59973 (@stecasta, Apache-2.0), `_quantize_nvfp4` of `quantization/online/lm_head.py`, as carried by salient-data/qwen38-next-dgx-recipe@faf5cb30 (patch 0003) |

Written by Aiko Academy on 2026-10-12, Apache-2.0, as a modified file of vLLM. The log line it prints at start-up
is in French (`tete cible bfloat16 ; brouillon NVFP4 (Marlin)`). sha256: `../../MANIFEST.sha256`.

## Witness

`tests/draft-head-witnesses.sh`: on CPU, the hook is active, the set's logits equal the BF16 reference and the
others are `-inf`; with `--gpu`, the NVFP4 Marlin product is compared with BF16 (cosine) and timed at M = 1.

## Port to vLLM v0.33.0 (branch `v0.33-port`, 2026-11-04)

On this branch the overlay targets `vllm/vllm-openai:v0.33.0` (digest `sha256:d825baf9...`, tag commit `4ba787ec99`, the same as v0.33.0rc3); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.32.0 base to overlay) replayed on the v0.33.0 file by GNU `patch --fuzz=0`; every file was also merged by `git merge-file` (base v0.32.0) as a second port. Image hashes of the v0.33.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.33.0 image, CPU, no network: `tests/overlay-import.sh`, 40 OK, 0 FAIL (2026-11-04, 17:58 UTC).

The served `mtp.py` (sha256 `a1360909`) is, in this order: the hooked v0.33.0 file of `../draft-vocab/`; the NVFP4
additions, replayed at fuzz 0 (the three-way merge of the v0.32.0 change onto it is clean and gives the same file);
then blazux's patch 18 (`../mtp-name-prefilter/`), which wraps the drafter's `load_weights` return in a name
keep-filter. `tests/draft-head-witnesses.sh` in the v0.33.0 image: 6 OK, 0 FAIL on CPU (17:58 UTC). vLLM v0.33.0 also
ships an upstream quantized draft head (vllm#59973, `draft_lm_head_quantization`, all 248 320 rows): not used here.


## Port to vLLM v0.34.0 (branch `v0.34-port`, 2026-12-03)

On this branch the overlay targets `vllm/vllm-openai:v0.34.0` (digest `sha256:20fdb089...`, tag commit `62d4bc3c7e`); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.33.0 base to the overlay of the v0.33.0 port) replayed on the v0.34.0 file by GNU `patch --fuzz=0`; the same replay on the v0.33.0 bases gave the 26 files of that port back, byte for byte. The v0.34.0 bases extracted from the image equal the files of the GitHub tag; their hashes are in `../../serve/image-base.sha`. Imports and checks in the v0.34.0 image, CPU, no network: `tests/overlay-import.sh`, 47 OK, 0 FAIL (2026-12-03, 08:56 UTC).

The served `mtp.py` (sha256 `c1e185a3`) was built twice, with the same result byte for byte: our v0.33.0 change
replayed at fuzz 0 on the v0.34.0 file (base `a19e7f24`), and the chain of the v0.33.0 port (blazux's hook played by
`patch_mtp_draft_vocab.py`, the NVFP4 additions of v0.32.0 replayed at fuzz 0, then blazux's patch 18 script).
`tests/draft-head-witnesses.sh` in the v0.34.0 image: 6 OK, 0 FAIL on CPU (08:52 UTC).

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`; a replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).
