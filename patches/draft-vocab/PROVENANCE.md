# Provenance: reduced draft vocabulary of the MTP drafter

The MTP drafter scores the 248 320 rows of the output head at every draft step, and almost none of them is ever
its argmax. With this hook, it only scores 65 536 rows chosen in advance (a 320 MiB private copy); the others are
`-inf`. The target verifies every drafted token, so the set changes the acceptance rate, and it can also change a
greedy text (measured on 2026-10-18, `docs/method.md`).

## Sources

| item | value |
|---|---|
| blazux | https://github.com/blazux/qwen3.8-Flash-DGX, commit `7d0798e8c3aaacee8c72afb302aa4247fe4277a7` (2026-10-09), Apache-2.0 (`LICENSE-blazux`, abbreviated; full text in `../../LICENSES/blazux-Apache-2.0.txt`) |
| retrieved | 2026-10-12, `raw.githubusercontent.com` at the commit, files only |
| public corpus | `public-corpus.tsv`: 213 Wikipedia featured articles at fixed revisions (123 French, 90 English), 738 files of vllm-project/vllm (tag v0.31.0), microsoft/TypeScript (tag v5.9.3) and tokio-rs/tokio (tag tokio-1.47.1) at fixed commits, each with the sha256 of its bytes; frozen on 2026-10-18 by `../../tools/freeze_public_corpus.py` |

## Files

| file | origin | role |
|---|---|---|
| `patch_mtp_draft_vocab.py` | blazux, `src/`, verbatim | appends the hook to `mtp.py`; played once, here, to make the mounted file |
| `vllm-overlay/models/qwen4_exp/nvidia/mtp.py` | `mtp.py` of `vllm/vllm-openai:v0.32.0` plus the hook, nothing else (replayed without fuzz) | under `VLLM_MTP_DRAFT_VOCAB=<ids.npy>`, replaces `Qwen4ExpMTP.compute_logits`. Kept for reference: `serve.sh` mounts `../draft-nvfp4-head/`, which starts with this file |
| `build_draft_vocab.py` | blazux, `tools/`, verbatim | the original builder, kept for reference |
| `draft_vocab_65536.npy` | blazux, `src/`, verbatim | blazux's published set (English and code); used here as the complement of the public set |
| `build_draft_vocab_public.py` | Aiko Academy, Apache-2.0 | rule of `build_draft_vocab.py` plus a complement: remaining slots filled from blazux's set by decreasing id |
| `fetch_public_corpus.py` | Aiko Academy, Apache-2.0 | downloads `public-corpus.tsv`, refuses any byte that differs, cleans wikitext |
| `public-corpus.tsv` | Aiko Academy | the frozen corpus manifest |
| `temoin_crochet.py` | Aiko Academy, Apache-2.0 | CPU witness of the hook in the image (French messages): hook active, logits of the set equal to the full logits, the others at `-inf` |
| `LICENSE-blazux` | blazux | licence, as published |

## The set we serve and the set we publish

Our own service uses a set built on our private texts; it stays private. This repository builds its set from the
public corpus above (`serve/prepare.sh draft-vocab`, output `build/draft_vocab_public_65536.npy`, sha256
`19a4415d6146a0fc91355674a11d9929d0e726da56656096a9a52c3d168368a8`, rebuilt to the byte on 2026-10-18 and checked by
`prepare.sh`). The difference
between the two (coverage of the benchmark outputs, acceptance, throughput) is measured and published in
`results/` and in the README.

The Wikipedia text is licensed CC BY-SA 4.0 and is not redistributed: only the manifest (revision ids and hashes)
is, and the `.npy` holds token ids only.

## Review (2026-10-12)

- No network, no `subprocess`, no `eval` or `exec` in the two third-party Python files. The hook only reads the
  `.npy` named by the variable (`np.load` without pickle: int32 only).
- Replaced function (unchanged from v0.31.0 to v0.32.0): `return self.logits_processor(self.lm_head, hidden_states)`, with
  `LogitsProcessor(config.vocab_size)` (scale 1, no soft cap), TP 1: same logits, restricted to the set.
- The drafter samples greedily (`draft_sample_method = "greedy"`, default, read back on the serving container):
  the set only changes the drafter's argmax. Greedy texts were identical when the set first went into service
  (2026-10-12); with the public set, French and English prose diverged, code did not (2026-10-18).
- The 320 MiB copy is created at the first call, after the KV pool is sized: outside the memory budget.
- Since 2026-12-16 the served recipe sets `draft_sample_method = "probabilistic"`: the drafter samples from logits
  that are -inf outside the set, and vLLM gives those same logits to the rejection sampler's ratio test. The output
  distribution is still the target's; the set limits which tokens can be drafted, not which can be output.

## Port to vLLM v0.33.0 (branch `v0.33-port`, 2026-11-04)

On this branch the overlay targets `vllm/vllm-openai:v0.33.0` (digest `sha256:d825baf9...`, tag commit `4ba787ec99`, the same as v0.33.0rc3); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.32.0 base to overlay) replayed on the v0.33.0 file by GNU `patch --fuzz=0`; every file was also merged by `git merge-file` (base v0.32.0) as a second port. Image hashes of the v0.33.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.33.0 image, CPU, no network: `tests/overlay-import.sh`, 40 OK, 0 FAIL (2026-11-04, 17:58 UTC).

`vllm-overlay/models/qwen4_exp/nvidia/mtp.py`, kept for reference, is the v0.33.0 `mtp.py` (sha256 `86126a83`; from
v0.32.0 one import moved) plus blazux's hook, played by `patch_mtp_draft_vocab.py`: sha256 `dade5e39`. Positive
control: the same script on the v0.32.0 file gives the previous overlay byte for byte.


## Port to vLLM v0.34.0 (branch `v0.34-port`, 2026-12-03)

On this branch the overlay targets `vllm/vllm-openai:v0.34.0` (digest `sha256:20fdb089...`, tag commit `62d4bc3c7e`); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.33.0 base to the overlay of the v0.33.0 port) replayed on the v0.34.0 file by GNU `patch --fuzz=0`; the same replay on the v0.33.0 bases gave the 26 files of that port back, byte for byte. The v0.34.0 bases extracted from the image equal the files of the GitHub tag; their hashes are in `../../serve/image-base.sha`. Imports and checks in the v0.34.0 image, CPU, no network: `tests/overlay-import.sh`, 47 OK, 0 FAIL (2026-12-03, 08:56 UTC).

`vllm-overlay/models/qwen4_exp/nvidia/mtp.py`, kept for reference, is the v0.34.0 `mtp.py` (sha256 `a19e7f24`) plus
blazux's hook, played by `patch_mtp_draft_vocab.py`: sha256 `ad6bfb2b`. Positive control: the same script on the
v0.33.0 file gives the previous overlay byte for byte.

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`; a replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).
