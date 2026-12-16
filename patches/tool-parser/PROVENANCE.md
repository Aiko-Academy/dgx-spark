# Provenance: repaired Qwen tool parser (literal `<tool_call>` in prose)

Defect of the v0.31.0 parser on this model: the text that follows a literal `<tool_call>` written in an answer is
lost on the chat path, or becomes a fabricated tool call. Replaying the same generation without the parsers gives
the full text. This patch changes no decoding, no kernel, no weight, no KV.

## Source

| item | value |
|---|---|
| repository | https://github.com/blazux/qwen3.8-Flash-DGX, commit `427907ac2f9ef6d5c5ef055188d6e5f71a2a033f` (2026-10-19), Apache-2.0 (`LICENSE-blazux`, abbreviated, unchanged since `a9ec989`; full text in `../../LICENSES/blazux-Apache-2.0.txt`) |
| patch 19 | original fixes and fixtures by Chaos2522 in blazux/qwen3.8-Flash-DGX issue #31, ported by blazux; Apache-2.0 (`tests/issue31_safe_output/LICENSE` and `NOTICE` of the commit above). Chat Completions follow-up of 2026-10-19 by blazux, on a report by FinSnow (issue #56) |
| upstream patches | `upstream-patches/`: `qwen-tool-preamble.patch` (12), `qwen-tool-marker-guard.patch` (13, requires 12), `qwen-safe-output.patch` (19, requires 12 and 13), verbatim |
| base | image `vllm/vllm-openai:v0.35.0`, files under `/usr/local/lib/python3.14/dist-packages/vllm/` (`../../serve/image-base.sha`) |

## How the overlay was made

The nine files were read from the v0.32.0 image with `docker run --rm --entrypoint cat`, then the three patches
applied in the order 12, 13, 19 with GNU `patch --batch --forward --fuzz=0 -p1`: no fuzz, line offsets only, except
two hunks of patch 19 in `responses/serving.py` (the Responses API changed in v0.32.0). Aiko Academy ported those two
by hand: the non-streaming path wraps `_make_response_output_items` (now called only when no streamed items exist)
in the `GenerationError` handler, and the streaming checks sit before `maybe_filter_parallel_tool_calls`. A second,
independent port (the overlay's whole diff against v0.31.0 applied to v0.32.0) gives the same eight other files. The
nine files import in the image (`tests/overlay-import.sh`). On v0.31.0 the three patches applied with no offset. `vllm-overlay/` holds the result (modified files of vLLM, Apache-2.0), mounted read-only on the image
path. `EMPREINTES.sha256` lists the sha256 of the result. The upstream tests (67 methods, 21 fixtures) target a source
tree that the image does not ship: not replayed here.

## Chat Completions follow-up (2026-10-19)

The first port of patch 19 (commit `a9ec989`, served by this recipe until v0.32.0-2) enforced the offered-name list on
both APIs. On Chat Completions, a call to a tool the request did not offer then became an empty turn ending in `stop`,
and an unoffered call followed by valid ones delivered the first valid call at index 1. blazux restored the earlier
Chat contract in `427907ac` (issue #56): known names and `functions.` / `tools.` aliases resolve first, an unknown name
is passed through unchanged for the client to reject, Responses stays strict. The follow-up touches two of the nine
files, `parser/qwen3.py` and `parser/engine/parser_engine.py` (the rejection warning now carries the bounded name). Both
were rebuilt as above, from the image files with patches 12, 13 and the new 19, no fuzz; the seven other files are
byte-identical to the first port, and the `responses/serving.py` section of patch 19 did not change, so the hand port
described above is kept as is.

Witness: blazux's `chat_compat_tests.py` and `chat_fixture.py` at `427907ac` (synthetic engine frames through the
installed Chat producer; no model, GPU or network), run in a throwaway CPU container of the image. The fixture names
the `qwen3_coder` parser; the served `qwen3_xml` maps to the same `Qwen3EngineToolParser`. On 2026-10-20, with the first
port mounted, `test_unknown_call_reaches_chat_client_instead_of_empty_stop` failed (`['stop']` instead of
`['tool_calls']`) while the bare image passed it.

## Remaining defect

The marker guard of patch 13 only recognises a code block indented by three spaces at most. Inside a list item, a
block indented by four spaces is not seen, and a `<tool_call>` example in it opens a real call or cuts the answer.
Witness without a server: `marker-guard-witness/run.sh` (cases C and E red, A, B and D as expected). Case E replays
to the byte an answer of the served model to our witness prompt (Hungarian, 2026-10-17 14:25:44, `piece.json`).
Not covered by the two deliberate exclusions of blazux's README.

## Port to vLLM v0.33.0 (branch `v0.33-port`, 2026-11-04)

On this branch the overlay targets `vllm/vllm-openai:v0.33.0` (digest `sha256:d825baf9...`, tag commit `4ba787ec99`, the same as v0.33.0rc3); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.32.0 base to overlay) replayed on the v0.33.0 file by GNU `patch --fuzz=0`; every file was also merged by `git merge-file` (base v0.32.0) as a second port. Image hashes of the v0.33.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.33.0 image, CPU, no network: `tests/overlay-import.sh`, 40 OK, 0 FAIL (2026-11-04, 17:58 UTC).

The ten files are `vllm/vllm-openai:v0.33.0` plus blazux's `src/patches/qwen-parser-v033.patch` at commit `17b025f8`
(2026-11-04: patches 12, 13, 19 and 21 rebased together on the 0.33 incremental parser), applied with GNU
`patch --batch --forward --fuzz=0 -p1`, without fuzz; then one guard by Aiko Academy in `parser/qwen3.py` (below).
The patch is kept verbatim in `upstream-patches/qwen-parser-v033.patch` (git blob `ea22cfc8`).

Patch 21, joined here, is `qwen-tool-argument-schema.patch` (Chaos2522's schema2 repair in blazux issue #31, ported by
blazux; kept verbatim, git blob `deeba34b`): a sole accidental `arguments` wrapper is unwrapped only if the original
fails the uniquely offered schema and the unwrapped object passes it; Responses fails a schema-invalid call before it
exposes a function-call item. It adds `parser/engine/argument_validation.py` (new, mounted by `serve.sh`), which
needs `jsonschema` and `referencing`; the image has jsonschema 4.26.0.

### A second port, and how the two compare

Our v0.32.0 overlay plus patch 21 (which applies to it at fuzz 0, without offset) was merged onto v0.33.0 with
`git merge-file` (base v0.32.0), independently of blazux's port. `abstract_parser.py`, `adapters.py`,
`parser_engine.py`, `streaming_parser_engine.py` and `nemotron_v3.py` merge cleanly and equal blazux's files byte for
byte; `argument_validation.py` is the same file. The other four conflict; each conflict was resolved by hand:

| file | what v0.33.0 changed there | resolution | against blazux |
|---|---|---|---|
| `responses/protocol.py` | it ships `ResponseIncompleteEvent` itself (import, class, union member) | our copies dropped; `ResponseFailedEvent`, `ResponseError`, `ResponseErrorEvent` and the `error` field kept | identical |
| `parser_engine_config.py` | a `__post_init__` that checks `arg_value_extender` | our four fields, then `__post_init__` | identical |
| `qwen3.py` | four TOOL_NAME and TOOL_ARGS transitions (issue 58227) that our overlay already adds, and `_param_value_extender` | our name resolver and the extender both kept; upstream's comments on the shared transitions | identical |
| `responses/serving.py` | the terminal event in a `terminal_event` variable, `ResponseIncompleteEvent`, a `finish_reason` local | our status mapping (completed, incomplete, failed) assigns `terminal_event`, then upstream's single yield; both locals kept | one difference: an `if output.finish_reason == "stop" and not has_nonreasoning_output:` that our v0.32.0 hand port wraps on four lines, blazux on one; same tokens |

blazux's text is shipped, so the overlay is reproducible by one command from a published patch.

### A guard added by Aiko Academy: `</function>` closes the open value

Patch 19 makes the `(TOOL_ARGS, FUNC_END)` transition feed `</function>` to the argument stream, and its converter
closes an unterminated last parameter on it. vLLM v0.33.0 adds an argument-value extender that streams each delta into
an open string value until a parameter end, and `</function>` is not one. With both, a call whose last parameter ends
at `</function>` without `</parameter>` gave Chat Completions arguments such as `{"cmd": "ls -la /tmp</function>`:
invalid JSON with the tag inside, on the streamed path and, through the Chat producer, on the full one. The served
v0.32.0 overlay gives `{"cmd": "ls -la /tmp"}`; the bare v0.33.0 image gives a truncated stream and `{}`. Responses was
not touched (its arguments wait for the closing tag). The guard, in `_qwen3_arg_value_extender`, returns no extender
once the raw arguments end with `</function>` and ends the live one on a delta that contains it; the full conversion
then takes over. Witness: `func-end-witness/run.sh`. Found on 2026-11-04; not yet reported to blazux.

### Checks in the v0.33.0 image (CPU, no network, 2026-11-04, 18:01 to 18:15 UTC)

| check | result |
|---|---|
| vLLM v0.33.0 `tests/parser/engine` (6 038 tests), plus blazux's `qwen-tool-preamble-tests.patch` and `qwen-tool-marker-guard-tests.patch` (51 more) | bare image: 6 038 passed. With the overlays: 6 088 passed, 1 failed, `TestTruncatedToolOpenerStreamParity::test_content_around_unpromoted_tool_block_stays_ordered`. It expects `A <tool_call>garbage</tool_call> B` to lose the block; patch 12 keeps a `<tool_call>` that no function header follows as text. Both paths give the same text, so the parity the test is about holds |
| blazux `tests/issue31_safe_output/run_qa.py` at `17b025f8` | 67 of 67 methods; 21 byte-fidelity cases, 0 stream or chunk mismatches |
| blazux `tests/issue31_schema_arguments/run_qa.py`, manifest of our ten file hashes | author schema 23 methods, 1 failure, the one blazux documents (dotted namespace aliases); integration 11 of 11; Chat compatibility 10 of 10 |
| `func-end-witness/run.sh` | 28 OK, 0 FAIL; on blazux's port without the guard, 15 FAIL, all on the streamed Chat path |
| `marker-guard-witness/run.sh` | unchanged from v0.32.0: C and E red, A, B and D as expected (the remaining defect above stands) |

`EMPREINTES.sha256` lists the ten files.


## Port to vLLM v0.34.0 (branch `v0.34-port`, 2026-12-03)

On this branch the overlay targets `vllm/vllm-openai:v0.34.0` (digest `sha256:20fdb089...`, tag commit `62d4bc3c7e`); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.33.0 base to the overlay of the v0.33.0 port) replayed on the v0.34.0 file by GNU `patch --fuzz=0`; the same replay on the v0.33.0 bases gave the 26 files of that port back, byte for byte. The v0.34.0 bases extracted from the image equal the files of the GitHub tag; their hashes are in `../../serve/image-base.sha`. Imports and checks in the v0.34.0 image, CPU, no network: `tests/overlay-import.sh`, 47 OK, 0 FAIL (2026-12-03, 08:56 UTC).

blazux has published no parser patch for v0.34.0 (`src/patches/` at `26370b8`, 2026-11-29, holds
`qwen-parser-v033.patch` only): the ten files are our v0.33.0 overlay replayed on v0.34.0.

| file | v0.34.0 base | how | overlay |
|---|---|---|---|
| `responses/protocol.py` | `27c1885c` | fuzz 0 | `8d5a3259` |
| `responses/serving.py` | `53869457`, unchanged | as is | `f0267345` |
| `abstract_parser.py` | `cdb468dd` | fuzz 0 | `482e1127` |
| `engine/adapters.py` | `7d3aba3c` | fuzz 0 | `2e964e9e` |
| `engine/argument_validation.py` | absent from the image | unchanged | as on v0.33.0 |
| `engine/parser_engine.py` | `436e30ad` | 12 of 13 hunks at fuzz 0; hunk 12 by hand | `206291a8` |
| `engine/parser_engine_config.py` | `a1b6e018` | fuzz 0 | `7f0648fa` |
| `engine/streaming_parser_engine.py` | `3edb287e` | hunk 3 at fuzz 2, reviewed: its last context line, `self._reset_array_state()`, is `self._reset_json_collection_state()` in v0.34.0 (a rename); the added lines land before it | `5ac8e2bf` |
| `nemotron_v3.py` | `8ea9bbc5`, unchanged | as is | `e77d7cd4` |
| `qwen3.py` | `36e518b9` | 7 of 10 hunks at fuzz 0; hunks 2, 4 and 9 by hand | `99f6b3fb` |

- `parser_engine.py`, hunk 12: v0.34.0 dropped the unused `idx` of the slot loop of the full extraction. Our hunks 9
  to 11, applied, call `_normalize_tool_arguments(..., idx)` and `_log_rejected_tool(idx)` in that loop, so the patch
  output imports and would raise `NameError` at the first tool call. The loop is back on `enumerate`, with our
  `_skip_incomplete_tool_slot(idx)` and the name kept unstripped under a name resolver, as on v0.33.0.
- `qwen3.py`: v0.34.0 makes the argument conversion incremental (`_ClosedParams`: the closed parameters already parsed
  are reused while a call streams) and wraps the converter and the extender in `functools.partial` after
  `super().__init__`. Hunk 2: `</function>` is stripped and closes the open value, now through `partial or
  func_closed` passed to `_qwen3_parse_params` (the name `closed` is taken by the cache). Hunk 4: our `</function>`
  guard around the new extender signature. Hunk 9: hunk 8 had applied alone and left `__init__` unparsable (a
  dangling `),`); the configuration with `defer_reasoning_tool_start` is built as on v0.33.0, upstream's
  `_ClosedParams` wrapping follows `super().__init__`, then our attributes and methods, verbatim from the v0.33.0
  overlay.

### Checks in the v0.34.0 image (CPU, no network, 2026-12-03, 08:52 to 09:01 UTC)

| check | result |
|---|---|
| vLLM v0.34.0 `tests/parser/engine` | bare image: 6 974 passed. With blazux's `qwen-tool-preamble-tests.patch` and `qwen-tool-marker-guard-tests.patch` (17b025f8, 51 more tests), the ten files and `../stripped-eos/`: 7 024 passed, 1 failed, the same `TestTruncatedToolOpenerStreamParity::test_content_around_unpromoted_tool_block_stays_ordered` as on v0.33.0 (patch 12 keeps such a block as text). Without `../stripped-eos/`: the same counts |
| blazux `tests/issue31_safe_output/run_qa.py` at `17b025f8`, with `../stripped-eos/` | 67 of 67 methods; 21 byte-fidelity cases, 0 stream or chunk mismatches |
| blazux `tests/issue31_schema_arguments/run_qa.py`, manifest of our eleven installed files | author schema 23 methods, 1 failure, the one blazux documents (dotted namespace aliases); integration 11 of 11; Chat compatibility 10 of 10 |
| `func-end-witness/run.sh` | 28 OK, 0 FAIL |
| `marker-guard-witness/run.sh` | unchanged: C and E red, A, B and D as expected |

The vLLM tests ran from `/qa` with `--confcutdir=tests/parser` (the root `conftest.py` imports `tblib`, absent from the
image) and an empty `tests/__init__.py` (the image ships another top-level `tests` package). `EMPREINTES.sha256`
lists the ten files.

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`, except `responses/serving.py`: its checks carried by
hand bear one plain `# Aiko Academy:` comment (line 1313). A replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).
