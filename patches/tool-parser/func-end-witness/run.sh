#!/usr/bin/env bash
# Plays witness.py against the ten tool-parser files of this repository, in a container of the image with no network
# and no GPU: a serving container is not touched. Green: the arguments of a call that ends at </function> without
# </parameter> stay valid JSON in Chat Completions (streamed and not) and in Responses. OVERLAY=<dir> plays it against
# another vllm-overlay tree (for instance blazux's port without the guard of parser/qwen3.py, which is red).
#   IMAGE=vllm/vllm-openai:v0.33.0 patches/tool-parser/func-end-witness/run.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.32.0}"
OVERLAY="${OVERLAY:-$HERE/../vllm-overlay}"
VP=/usr/local/lib/python3.12/dist-packages/vllm
M=()
for f in entrypoints/openai/responses/protocol.py entrypoints/openai/responses/serving.py parser/abstract_parser.py \
         parser/engine/adapters.py parser/engine/argument_validation.py parser/engine/parser_engine.py \
         parser/engine/parser_engine_config.py parser/engine/streaming_parser_engine.py parser/nemotron_v3.py \
         parser/qwen3.py; do
  M+=(-v "$OVERLAY/$f:$VP/$f:ro")
done
docker run --rm --network none --cpus 2 --memory 4g -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu "${M[@]}" \
  -v "$HERE":/t:ro --entrypoint python3 "$IMAGE" /t/witness.py 2>&1 \
  | grep -v -E "^(INFO|WARNING|DEBUG|W[0-9]{4} )|vllm\._C|deprecated|Rejected tool call"
exit "${PIPESTATUS[0]}"
