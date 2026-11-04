"""Witness: a Qwen XML tool call whose last parameter ends at </function>, without </parameter>.

Patch 19 (blazux) makes the (TOOL_ARGS, FUNC_END) transition feed "</function>" to the argument stream, and its
converter closes an unterminated last parameter on it. vLLM v0.33.0 adds an argument-value extender that streams
every delta into an open string value until a parameter end. Without the guard in parser/qwen3.py, the extender
takes "</function>" for value text: the Chat Completions arguments become '{"cmd": "ls -la /tmp</function>', invalid
JSON, streamed and non-streamed alike. This plays the installed Qwen3Parser with a mock tokenizer (as vLLM's
tests/parser/engine do), chunks of 1, 2, 3, 7 and the whole text; no model, no network, no tool runs.
Controls: a call with </parameter>, and the Responses API (its arguments wait for the closing tag).
"""
import json
import sys
from unittest.mock import MagicMock

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.qwen3 import Qwen3Parser

VOCAB = {"<tool_call>": 100, "</tool_call>": 101, "<think>": 102, "</think>": 103}
TOOL = {"name": "exec_command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}


def tokenizer():
    t = MagicMock()
    t.encode.return_value = [1, 2, 3]
    t.get_vocab.return_value = dict(VOCAB)
    t.all_special_tokens = list(VOCAB)
    t.all_special_ids = list(VOCAB.values())
    return t


def parser(request):
    return Qwen3Parser(tokenizer(), tools=request.tools, chat_template_kwargs={"enable_thinking": False})


def streamed(text, size, request):
    p, args, pieces = parser(request), {}, []
    i = 0
    while i < len(text):  # never split a special token across chunks, as the tokenizer would not
        j = min(i + size, len(text))
        for tok in VOCAB:
            k = text.find(tok, i, j + len(tok))
            if i < k < j < k + len(tok):
                j = k
            elif k == i and j < i + len(tok):
                j = i + len(tok)
        pieces.append(text[i:j])
        i = j
    for n, piece in enumerate(pieces):
        ids = [v for t, v in VOCAB.items() if t in piece]
        d = p.parse_delta(piece, ids, request, prompt_token_ids=[1], finished=n == len(pieces) - 1)
        for tc in (d.tool_calls if d and d.tool_calls else []):
            if tc.function and tc.function.arguments:
                args[tc.index] = args.get(tc.index, "") + tc.function.arguments
    return args.get(0)


def full(text, request):
    r = parser(request).extract_tool_calls(text, request)
    return r.tool_calls[0].function.arguments if r.tool_calls else None


def judge(args):
    try:
        return isinstance(json.loads(args), dict) and "</function>" not in args
    except (TypeError, json.JSONDecodeError):
        return False


HEAD = "<tool_call>\n<function=exec_command>\n<parameter=cmd>"
CASES = [("control, </parameter> present", HEAD + "\nls -la /tmp\n</parameter>\n</function>\n</tool_call>", True),
         ("no </parameter>, value on its own line", HEAD + "\nls -la /tmp\n</function>\n</tool_call>", False),
         ("no </parameter>, inline value", HEAD + "ls -la /tmp</function>\n</tool_call>", False),
         ("no </parameter>, long value", HEAD + "\necho " + "abc " * 40 + "\n</function>\n</tool_call>", False)]
chat = ChatCompletionRequest(model="qwen", messages=[], tools=[{"type": "function", "function": TOOL}])
resp = ResponsesRequest(model="qwen", input="witness", tools=[dict(type="function", **TOOL)])
red = 0
for name, text, control in CASES:
    ref = full(text, chat)
    rows = [("Chat, non-streamed", ref, judge(ref))]
    for size in (1, 2, 3, 7, len(text)):
        got = streamed(text, size, chat)
        rows.append((f"Chat, chunks of {size}", got, judge(got) and judge(ref) and json.loads(got) == json.loads(ref)))
    r = full(text, resp)
    rows.append(("Responses, non-streamed", r, judge(r)))
    for where, args, ok in rows:
        red += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name}{' (control)' if control else ''}: {where}: {args!r:.60}")
print(f"\n{red} FAIL")
sys.exit(1 if red else 0)
