# Provenance: the API key required on every route

vLLM v0.32.0 checks the key only on paths that start with `/v1`, `/v2`, `/inference` or `/cohere`. On a server
started with a key, `POST /invocations` still serves inference without it (measured on our server on 2026-10-19:
200 without a key), and `/tokenize`, `/detokenize`, `/metrics`, `/version`, `/ping` and `/openapi.json`
answer without it too (vllm-project/vllm#58144, open). This overlay requires the key on every route except
`GET /health`, a liveness check that returns no data.

## Sources

| item | value |
|---|---|
| base file | `vllm/entrypoints/serve/middleware/authenticate.py` of the v0.32.0 tag (sha256 `ceb576aa`), Apache-2.0, vLLM contributors |
| upstream issue | vllm-project/vllm#58144 (2026-09-22, open) |
| change | `OPEN_PATHS = {("GET", "/health")}` replaces the prefix test; OPTIONS stays open as upstream |
| licence | Apache-2.0 |

## Checks

| check | result |
|---|---|
| middleware in the v0.32.0 image, CPU, no network (2026-10-19, 11:48) | v0.32.0 file: /metrics, /version, /ping, /openapi.json, /tokenize, /detokenize and /invocations pass without a key. This file: 401 on all of them without a key or with a wrong key, 200 with the key; GET /health open |
| served on 2026-10-19 (12:32 to 12:44) | the same, over HTTP; our clients (OpenAI and Anthropic APIs, a metrics reader that sends the key) answered |

Before you serve it: every client that reads `/metrics`, `/tokenize`, `/detokenize` or `/version` must send the
key. The benches of this repository send it when `VLLM_API_KEY` or `VLLM_API_KEY_FILE` is set.

sha256 of the overlay: `88bdb56207642cc297f4cd2f8c45a45c10ffe030911b35bcb6a4adfb00eacbcb`.

## Port to vLLM v0.33.0 (branch `v0.33-port`, 2026-11-04)

On this branch the overlay targets `vllm/vllm-openai:v0.33.0` (digest `sha256:d825baf9...`, tag commit `4ba787ec99`, the same as v0.33.0rc3); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.32.0 base to overlay) replayed on the v0.33.0 file by GNU `patch --fuzz=0`; every file was also merged by `git merge-file` (base v0.32.0) as a second port. Image hashes of the v0.33.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.33.0 image, CPU, no network: `tests/overlay-import.sh`, 40 OK, 0 FAIL (2026-11-04, 17:58 UTC).

The base file did not change from v0.32.0 to v0.33.0 (sha256 `ceb576aa`; vllm#58144 is still open): the overlay
is unchanged, sha256 `88bdb562`. In the v0.33.0 image: 401 on `/invocations` without the key, 200 with it, `GET /health`
open.


## Port to vLLM v0.34.0 (branch `v0.34-port`, 2026-12-03)

On this branch the overlay targets `vllm/vllm-openai:v0.34.0` (digest `sha256:20fdb089...`, tag commit `62d4bc3c7e`); `serve.sh` still defaults to v0.32.0 until the change is kept. "Fuzz 0" means our change (v0.33.0 base to the overlay of the v0.33.0 port) replayed on the v0.34.0 file by GNU `patch --fuzz=0`; the same replay on the v0.33.0 bases gave the 26 files of that port back, byte for byte. The v0.34.0 bases extracted from the image equal the files of the GitHub tag; their hashes are in `../../serve/image-base.sha`. Imports and checks in the v0.34.0 image, CPU, no network: `tests/overlay-import.sh`, 47 OK, 0 FAIL (2026-12-03, 08:56 UTC).

The base file did not change from v0.33.0 to v0.34.0 (sha256 `ceb576aa`; vllm#58144 is still open): the overlay is
unchanged, sha256 `88bdb562`. In the v0.34.0 image: 401 on `/invocations` without the key, 200 with it, `GET /health`
open.

## Port to vLLM v0.35.0 (branch `v0.35-port`, 2026-12-09)

On this branch the overlay targets `vllm/vllm-openai:v0.35.0` (digest `sha256:626d4b15...`); `serve.sh`
defaults to the same image on this branch. Our change (the v0.34.0 overlay minus its base) replayed on the
v0.35.0 file: `git merge-file` with the v0.34.0 base, second channel `patch --fuzz=0`. Conflicted files
carried by hand, each marked `# Aiko Academy (port v0.35.0)`; a replay that lands clean carries no marker.
Image hashes of the v0.35.0 bases: `../../serve/image-base.sha`. Imports and checks in the v0.35.0 image,
CPU, no network: `tests/overlay-import.sh` (run during the trial).
