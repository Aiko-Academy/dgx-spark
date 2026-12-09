#!/usr/bin/env bash
# Witness that every overlay of serve.sh compiles and imports in the pinned image, mounted where serve.sh mounts it,
# in a throwaway CPU container without network (a serving container is not touched). Then, under VLLM_FP8_HYBRID=1:
# the shim hooks modelopt.py, the QSA indexer projection is kept apart, and the draft-vocabulary hook is active; the
# drafter's M-RoPE cache is floored on max_model_len while the YaRN target is unchanged; the key guards /invocations;
# the checkpoint-mapped PLE storage is selected first, bound after loading, prefetched each step, and refused together
# with upstream disk_offload; the stripped-EOS scanner (patch 25) is mounted.
#   tests/overlay-import.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.35.0}"
M=()
while IFS= read -r line; do M+=("$line"); done < <(env -u SERVE_CONFIG PATCHES="$REPO/patches" PREFILL_CKPT_OPTOUT=1 bash "$REPO/serve/serve.sh" --print \
  | awk 'prev == "-v" && $0 ~ /\.py:/ {print "-v"; print} {prev = $0}')
# l'image sans aucun montage : un FAIL ici nomme la base de l'image, jamais un montage. Les fichiers
# que nos overlays RETIRENT (qsa.py sur v0.35.0) doivent rester importables tels qu'amont.
docker run -i --rm --network none -e CUDA_VISIBLE_DEVICES= --memory 6g --entrypoint python3 "$IMAGE" - <<'PY' \
  2>&1 | grep -v -i -E 'warning|vllm\._C|cuda runtime|cuda_home'
import importlib
for m in ["vllm.model_executor.layers.quantization.modelopt", "vllm.model_executor.model_loader.weight_utils",
          "vllm.models.qwen4_exp.nvidia.model", "vllm.models.qwen4_exp.nvidia.qsa", "vllm.models.qwen4_exp.nvidia.mtp",
          "vllm.v1.core.sched.scheduler", "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer",
          "vllm.entrypoints.openai.responses.protocol", "vllm.entrypoints.openai.responses.serving",
          "vllm.parser.engine.token_id_scanner", "vllm.config.engram", "vllm.models.qwen4_exp.common.ngram_embedding",
          "vllm.models.qwen4_exp.nvidia.model_state", "vllm.models.qwen4_exp.nvidia.ngram_embedding",
          "vllm.model_executor.layers.rotary_embedding.mrope", "vllm.entrypoints.serve.middleware.authenticate"]:
    try:
        importlib.import_module(m); print("OK    base sans montage:", m, flush=True)
    except Exception as e:
        print("FAIL  base sans montage:", m, type(e).__name__, e, flush=True)
PY
docker run -i --rm --network none -e CUDA_VISIBLE_DEVICES= -e VLLM_FP8_HYBRID=1 --memory 6g "${M[@]}" \
  -e VLLM_MTP_DRAFT_VOCAB=/v/draft_vocab_65536.npy -v "$REPO/patches/draft-vocab":/v:ro \
  --entrypoint python3 "$IMAGE" - <<'PY' 2>&1 | grep -v -i -E 'warning|vllm\._C|cuda runtime|cuda_home'
import importlib, inspect, os, py_compile, sys
ok = ko = 0
def check(cond, msg):
    global ok, ko
    print(("OK    " if cond else "FAIL  ") + msg, flush=True); ok += bool(cond); ko += (not cond)
root = "/usr/local/lib/python3.14/dist-packages/"
# qsa.py and model.py import each other: the model goes first, as vLLM loads it (true of the upstream file too).
mods = ["vllm.model_executor.layers.quantization.modelopt", "vllm.models.qwen4_exp.nvidia.model",
        "vllm.models.qwen4_exp.nvidia.qsa", "vllm.models.qwen4_exp.nvidia.mtp", "vllm.v1.core.sched.scheduler", "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer",
        "vllm.entrypoints.openai.responses.protocol", "vllm.entrypoints.openai.responses.serving",
        "vllm.parser.abstract_parser", "vllm.parser.engine.adapters", "vllm.parser.engine.argument_validation",
        "vllm.parser.engine.parser_engine",
        "vllm.parser.engine.parser_engine_config", "vllm.parser.engine.streaming_parser_engine",
        "vllm.parser.nemotron_v3", "vllm.parser.qwen3", "vllm.parser.engine.token_id_scanner", "vllm.config.engram",
        "vllm.models.qwen4_exp.common.ngram_embedding", "vllm.models.qwen4_exp.nvidia.model_state",
        "vllm.models.qwen4_exp.nvidia.ngram_embedding", "vllm.models.qwen4_exp.nvidia.ple_pageable",
        "vllm.model_executor.layers.rotary_embedding.mrope", "vllm.entrypoints.serve.middleware.authenticate",
        "vllm.model_executor.utils", "vllm.model_executor.parameter", "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.vocab_parallel_embedding", "vllm.model_executor.model_loader.weight_utils",
        "vllm.model_executor.layers.fused_moe.routed_experts", "vllm_fp8_hybrid_modelopt"]
# ou un overlay est RETIRE, son module reste celui de l'image : la propriete se lit dans le
# texte (qsa.py s'importe en second, apres model.py, a cause du cycle d'import amont).
for _m in mods:  # chaque fichier monte doit au moins compiler dans l'image
    try:
        py_compile.compile(root + _m.replace(".", "/") + ".py", doraise=True)
        print("OK    compile " + _m, flush=True)
    except py_compile.PyCompileError as e:
        print("FAIL  compile " + _m + ": " + str(e), flush=True)
for m in mods:
    try:
        importlib.import_module(m); check(True, f"import {m}")
    except Exception as e:
        check(False, f"import {m}: {type(e).__name__}: {e}")
# v0.35.0 : notre overlay qsa.py est retire (l'image porte deja la separation de la projection de
# l'indexeur, `del self.indexer.index_qk_proj`, et notre version 0.34 importait un nom renomme).
# La propriete se lit dans la SOURCE de l'image, pas par un import (qsa.py et model.py s'importent
# l'un l'autre : un import direct de qsa hors de l'ordre de chargement tourne en circulaire).
import vllm as _v
_qsa_src = open(root + "vllm/models/qwen4_exp/nvidia/qsa.py").read()
check("del self.indexer.index_qk_proj" in _qsa_src and "indexer.index_qk_proj" in _qsa_src,
      "QSA indexer projection kept apart (v0.35.0: the image's own qsa.py, our v0.34.0 overlay retired)")
import vllm.models.qwen4_exp.nvidia.mtp as mtp
check(mtp.Qwen4ExpMTP.compute_logits.__name__ == "_dv_compute_logits", "draft vocabulary hook active")
import vllm.model_executor.layers.quantization.modelopt as mo
check("vllm_fp8_hybrid_modelopt" in inspect.getsource(mo), "modelopt.py imports the FP8 shim")
import vllm.parser.qwen3 as q3
check("guard" in inspect.getsource(q3).lower() or "preamble" in inspect.getsource(q3).lower(), "repaired qwen3 parser mounted")
import types, warnings
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import get_rope
base = {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000}
rows = {}
for name, rp in (("drafter", dict(base, rope_type="default")),
                 ("target", dict(base, rope_type="yarn", factor=2.0, original_max_position_embeddings=262144))):
    vc = VllmConfig(device_config=DeviceConfig(device="cpu"))
    object.__setattr__(vc, "model_config", types.SimpleNamespace(max_model_len=524288, multimodal_config=None))
    with set_current_vllm_config(vc), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows[name] = get_rope(head_size=256, max_position=262144, rope_parameters=rp, dtype=torch.float32,
                              mrope_positions_factor=1).cos_sin_cache.shape[0]
check(rows["drafter"] == 524288, f"drafter M-RoPE cache floored on max_model_len: {rows['drafter']} rows")
check(rows["target"] == 524288, f"YaRN target M-RoPE cache unchanged: {rows['target']} rows")
import asyncio
import vllm.entrypoints.serve.middleware.authenticate as au
async def _app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []}); await send({"type": "http.response.body", "body": b""})
def status(method, path, key):
    got = {}
    async def send(m):
        if m["type"] == "http.response.start": got["s"] = m["status"]
    async def receive(): return {"type": "http.request", "body": b"", "more_body": False}
    hdr = [(b"authorization", b"Bearer " + key)] if key else []
    asyncio.run(au.AuthenticationMiddleware(_app, ["k"])({"type": "http", "method": method, "path": path, "root_path": "",
                                                         "headers": hdr, "query_string": b""}, receive, send))
    return got["s"]
check((status("POST", "/invocations", None), status("POST", "/invocations", b"k"), status("GET", "/health", None))
      == (401, 200, 200), "key required on /invocations, GET /health open")
import torch, vllm.model_executor.utils as wu
sites = {m: open(importlib.import_module(m).__file__).read().count("copy_weight_(") for m in
         ("vllm.model_executor.parameter", "vllm.model_executor.layers.linear", "vllm.model_executor.layers.vocab_parallel_embedding",
          "vllm.model_executor.model_loader.weight_utils", "vllm.model_executor.layers.fused_moe.routed_experts")}
check(sum(sites.values()) == 26, f"weight loaders: 26 copies through copy_weight_, upstream since v0.34.0 ({sites})")
d, s = torch.zeros(4096, dtype=torch.uint8), torch.arange(4096).to(torch.uint8)
wu.copy_weight_(d, s); check(torch.equal(d, s), "copy_weight_ copies byte for byte (CPU, the touch is off)")
import hashlib
import vllm.parser.engine.token_id_scanner as tis
# le sha amont n'est plus la propriete (le fichier est porte sur 0.35.0, il change a chaque port) :
# la propriete, c'est l'ancre du EOS final dont l'orthographe a ete retirees par le detokenizer.
_scanner = open(tis.__file__).read()
check("DROP_TERMINAL" in _scanner and "anchors" in _scanner.lower(),
      "token_id_scanner.py of patch 25 mounted (stripped final EOS keeps its anchor)")
from vllm.config.engram import EngramConfig
def refused(**kw):
    try:
        EngramConfig(**kw); return False
    except Exception:
        return True
check(not refused(checkpoint_mapped=True), "EngramConfig accepts checkpoint_mapped")
check(refused(checkpoint_mapped=True, disk_offload=True), "checkpoint_mapped and upstream disk_offload refused together")
import vllm.models.qwen4_exp.common.ngram_embedding as cne
bound = []
cne.Qwen4ExpPLEEmbeddingMethod.process_weights_after_loading(None, types.SimpleNamespace(bind_storage_after_loading=lambda: bound.append(1)))
check(bound == [1] and inspect.getsource(cne).count("def process_weights_after_loading(self, layer: nn.Module)") == 3,
      "PLE method binds checkpoint-mapped storage after loading (one method per class)")
import vllm.models.qwen4_exp.nvidia.ngram_embedding as nne
sel = inspect.getsource(nne.Qwen4ExpNGramEmbedding.__init__)
check("Qwen4ExpPLEPageableHostEmbedding" in nne.__all__ and sel.index("engram_config.checkpoint_mapped") < sel.index("engram_config.disk_offload"),
      "checkpoint_mapped selects the mapped PLE class before disk_offload and cpu_offload")
import vllm.models.qwen4_exp.nvidia.model_state as nms
check("self._get_page_prefetcher()" in inspect.getsource(nms.Qwen4ExpModelState.prepare_inputs),
      "model state queues the mapped PLE pages of each step")
import vllm.model_executor.layers.mamba.abstract as mab
os.environ["VLLM_DGX_SPLIT_PREFILL"] = "1"
optout = mab.get_mamba_prefill_checkpoint_alignment(None) is None
del os.environ["VLLM_DGX_SPLIT_PREFILL"]
try:
    mab.get_mamba_prefill_checkpoint_alignment(None); reached = False
except Exception:
    reached = True  # without the variable it walks the Mamba layers of a config (None here)
check(optout and reached, "checkpoint opt-out: None under VLLM_DGX_SPLIT_PREFILL=1, the layer walk otherwise")
print(f"\n{ok} OK, {ko} FAIL"); sys.exit(1 if ko else 0)
PY
exit "${PIPESTATUS[0]}"
