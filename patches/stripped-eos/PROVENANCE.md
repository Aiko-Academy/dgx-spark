# Provenance: a final EOS whose spelling was stripped keeps its own anchor (blazux patch 25)

A final `<|im_end|>` or `<|endoftext|>` token id can stay in the engine's token array after the serving detokenizer
removed its text. vLLM's token-id scanner then aligns that id with an earlier ordinary spelling of the same marker in
the text (a model that writes `<|im_end|>` in prose, in ordinary tokens): an answer can be reclassified as reasoning
or lose literal bytes. The patch accepts an exact text reconstruction after removing a trailing run of DROP terminals
and gives those terminals an empty spelling; it does not infer a split for context-dependent decoding. It changes no
sampling and no EOS stopping.

## Sources

| item | value |
|---|---|
| repository | https://github.com/blazux/qwen3.8-Flash-DGX, commit `ce833436` (2026-11-29), Apache-2.0 (`LICENSE-blazux`, the same file as in the other blazux overlays; full text in `../../LICENSES/blazux-Apache-2.0.txt`) |
| origin | blazux issue #31 (patch 25, "Preserve literal EOS text and answer channels when final EOS is hidden") |
| `stripped-eos.patch` | `src/parser_eos/`, verbatim (git blob `504ea155`) |
| `apply_patch.py`, `manifest.json` | `src/parser_eos/`, verbatim (git blobs `ed9e7592`, `9fde66bf`): applies the patch only to the reviewed source sha256 `5800a7db` and checks the result `c396de81` |
| `tests/repro_scanner.py`, `tests/test_scanner.py`, `tests/integration.py` | `tests/issue31_stripped_eos/`, verbatim (git blobs `12fa0f4e`, `489bd559`, `c0e981ac`) |
| base | `vllm/parser/engine/token_id_scanner.py` of `vllm/vllm-openai:v0.35.0`, sha256 `9c84fc10` (`../../serve/image-base.sha`); `5800a7db`, identical from v0.32.0 to v0.34.0, is the only source `apply_patch.py` accepts |
| retrieved | 2026-12-03, by `git clone` of the repository on the Spark |

## File

`vllm-overlay/parser/engine/token_id_scanner.py` (sha256 in `../../MANIFEST.sha256`) is the v0.35.0 file with
patch 25 replayed by `git merge-file` from the v0.34.0 output of `apply_patch.py` (`c396de81`, the manifest's patched
hash). `serve.sh` mounts it read-only on the image path.

## Review (2026-12-03)

No network, no `eval` or `exec`. `apply_patch.py` runs the `patch` program on a temporary copy and writes the target
only after its hash checks pass. The tests load the scanner source alone (no vLLM, torch, weights or GPU), except
`integration.py`, which imports the installed parser and a local tokenizer, never weights.

## Checks (v0.34.0 image, CPU, no network, 2026-12-03, 08:53 to 08:55 UTC)

| check | stock v0.34.0 scanner | this file |
|---|---|---|
| `tests/repro_scanner.py` (12 replays: EOS stripped, no EOS id, EOS visible, four chunk sizes) | 11 of 12, exit 1: the defect reproduces | 12 of 12 |
| `tests/test_scanner.py` (148 cases) | 72 failed, 76 passed | 148 passed |
| `tests/integration.py` (145 checks through the installed Qwen parser and our tokenizer files), with the ten files of `../tool-parser/` | fails on its first text case (`<|im_end|>`, thinking on, full parse) | 145 of 145 |

The parser suites of `../tool-parser/` were run with this file mounted (see its PROVENANCE). The sha256 of every file
here: `../../MANIFEST.sha256`.

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`; a replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).
