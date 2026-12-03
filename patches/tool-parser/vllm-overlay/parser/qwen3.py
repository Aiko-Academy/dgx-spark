# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 parser for tool calls and reasoning.

Qwen3 XML tool call format::

    <tool_call>
    <function=func_name>
    <parameter=key>value</parameter>
    </function>
    </tool_call>

The argument body consists of ``<parameter=NAME>VALUE</parameter>`` tags.
The ``_qwen3_arg_converter`` parses these into a JSON object.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import regex as re

from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ArgValueExtender,
    ParserEngineConfig,
    ParserState,
    Transition,
)

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
CHATML_TURN_BOUNDARIES = frozenset(("<|im_start|>", "<|im_end|>"))
FUNC_PREFIX = "<function="
FUNC_END = "</function>"
PARAM_START = "<parameter="
PARAM_END = "</parameter>"

_PARAM_RE = re.compile(
    r"<\s*parameter\s*=\s*([^>]*)>"
    r"(.*?)"
    r"(?:<\s*/\s*parameter\s*>|(?=<\s*parameter\s*=))",
    re.DOTALL,
)
_PARTIAL_PARAM_RE = re.compile(r"<\s*parameter\s*=\s*([^>]+)>(.*)$", re.DOTALL)
_PARAM_OPENER_RE = re.compile(r"<\s*parameter\s*=")


def _trim_wrapping_newlines(value: str) -> str:
    """Strip one leading and one trailing newline (the Qwen3 template markup)."""
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    return value


class _ClosedParams:
    """Closed parameters of a raw argument text, reused by longer texts.

    Raw arguments only grow while a call streams, so a parse of a text that
    extends ``text`` resumes after its last closed parameter.
    """

    __slots__ = ("text", "end", "params", "outside")

    def __init__(self) -> None:
        self.text = ""  # raw text the closed parameters depend on
        self.end = 0  # end of the last closed parameter in ``text``
        self.params: dict[str, str] = {}
        self.outside = ""  # text before ``end`` outside the closed parameters


def _qwen3_parse_params(
    raw_args: str, partial: bool, closed: _ClosedParams | None = None
) -> tuple[dict[str, str], re.Match | None]:
    """Return the closed parameters, trimmed, and the open trailing one."""
    params: dict[str, str] = {}
    outside: list[str] = []
    pos = 0
    if closed is not None and raw_args.startswith(closed.text):
        params.update(closed.params)
        outside.append(closed.outside)
        pos = closed.end
    start = pos

    for match in _PARAM_RE.finditer(raw_args, pos):
        outside.append(raw_args[pos : match.start()])
        params[match.group(1)] = _trim_wrapping_newlines(match.group(2))
        pos = match.end()

    if closed is not None and pos > start:
        # A value closed by the next opener holds only while that opener follows.
        opener = _PARAM_OPENER_RE.match(raw_args, pos)
        closed.text = raw_args[: opener.end() if opener else pos]
        closed.end = pos
        closed.params = dict(params)
        closed.outside = "".join(outside)

    open_param = None
    if partial:
        open_param = _PARTIAL_PARAM_RE.search("".join(outside) + raw_args[pos:])
    return params, open_param


def _qwen3_arg_converter(
    raw_args: str, partial: bool, closed: _ClosedParams | None = None
) -> str:
    func_closed = raw_args.endswith(FUNC_END)
    raw_args = raw_args.removesuffix(FUNC_END)
    params, open_param = _qwen3_parse_params(raw_args, partial or func_closed, closed)
    if open_param is not None and open_param.group(1):
        params[open_param.group(1)] = _trim_wrapping_newlines(open_param.group(2))

    return json.dumps(params, ensure_ascii=False)


def _qwen3_tool_name_resolver(name: str, is_valid) -> str | None:
    """Resolve only exact offered names or known namespaces around them."""
    if name and is_valid(name):
        return name
    stripped = name.strip()
    if stripped and is_valid(stripped):
        return stripped
    for prefix in ("functions.", "tools."):
        if stripped.startswith(prefix):
            candidate = stripped[len(prefix):]
            if candidate and is_valid(candidate):
                return candidate
    return None


# What ends an open value in ``_PARAM_RE``: a closing tag or the next opener.
_PARAM_VALUE_END_RE = re.compile(r"<\s*/\s*parameter\s*>|<\s*parameter\s*=")


def _param_value_end_window(text: str) -> str:
    """Return the suffix of *text* that may still grow into a value end."""
    start = text.rfind("<")
    if start == -1:
        return ""
    tail = text[start:]
    return tail if _PARAM_VALUE_END_RE.fullmatch(tail, partial=True) else ""


def _param_value_extender(
    raw_args: str, trim_newlines: bool, closed: _ClosedParams | None = None
) -> ArgValueExtender | None:
    """Extend the open trailing ``<parameter=...>`` value of *raw_args*.

    The extender streams exactly what the converter would for the same text.
    With *trim_newlines* it follows ``_trim_wrapping_newlines``: it drops a
    leading newline of the value and holds back a trailing one.
    """
    closed_params, match = _qwen3_parse_params(raw_args, True, closed)
    if match is None:
        return None
    name, value = match.group(1), match.group(2)
    # A repeated key keeps its first position, so its value is not last.
    if name in closed_params:
        return None

    window = _param_value_end_window(value)
    started = bool(value)
    held = "\n" if trim_newlines and value.endswith("\n") and value != "\n" else ""

    def extend(delta: str) -> str | None:
        nonlocal window, started, held
        text = window + delta
        if _PARAM_VALUE_END_RE.search(text):
            return None
        window = _param_value_end_window(text)
        if trim_newlines:
            text = held + delta
            if not started and text:
                started = True
                text = text.removeprefix("\n")
            held = "\n" if text.endswith("\n") else ""
            text = text[: len(text) - len(held)]
        else:
            text = delta
        return json.dumps(text, ensure_ascii=False)[1:-1]

    return extend


def _qwen3_arg_value_extender(
    raw_args: str, closed: _ClosedParams | None = None
) -> ArgValueExtender | None:
    # Aiko Academy, port to vLLM v0.33.0: the (TOOL_ARGS, FUNC_END) transition feeds
    # FUNC_END to the argument stream, and a call may end there without closing its
    # last parameter. FUNC_END closes the open value as </parameter> does; the full
    # conversion, which knows FUNC_END, then takes over.
    if raw_args.endswith(FUNC_END):
        return None
    extend = _param_value_extender(raw_args, trim_newlines=True, closed=closed)
    if extend is None:
        return None

    def extend_until_func_end(delta: str) -> str | None:
        return None if FUNC_END in delta else extend(delta)

    return extend_until_func_end


@functools.cache
def qwen3_config(
    thinking: bool = True,
    *,
    name: str = "qwen3",
    think_start: str = THINK_START,
    think_end: str = THINK_END,
    tool_start: str = TOOL_CALL_START,
    tool_end: str = TOOL_CALL_END,
    turn_boundary_tokens: frozenset[str] = frozenset(),
) -> ParserEngineConfig:
    return ParserEngineConfig(
        name=name,
        validate_tool_names=True,
        tool_name_resolver=_qwen3_tool_name_resolver if name == "qwen3" else None,
        initial_state=ParserState.REASONING if thinking else ParserState.CONTENT,
        wait_for_reasoning=thinking,
        turn_boundary_tokens=turn_boundary_tokens,
        terminals={
            # Reasoning terminals
            "THINK_START": think_start,
            "THINK_END": think_end,
            # Tool call terminals
            "TOOL_START": tool_start,
            "TOOL_END": tool_end,
            "FUNC_PREFIX": FUNC_PREFIX,
            "FUNC_END": FUNC_END,
            "PARAM_START": PARAM_START,
            "PARAM_END": PARAM_END,
            "CLOSE_ANGLE": ">",
        },
        token_id_terminals={
            "THINK_START": think_start,
            "THINK_END": think_end,
            "TOOL_START": tool_start,
            "TOOL_END": tool_end,
        },
        transitions={
            # -- Reasoning transitions --
            (ParserState.REASONING, "THINK_START"): Transition(
                ParserState.REASONING,
                (),
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            # Absorb duplicate </think> — model may emit it after
            # already transitioning to CONTENT; drop it silently.
            (ParserState.CONTENT, "THINK_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
            # Tool call directly from reasoning (implicit end)
            (ParserState.REASONING, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.REASONING_END, EventType.TOOL_CALL_START),
            ),
            # -- Tool call transitions --
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.REASONING_END, EventType.TOOL_CALL_START),
            ),
            # Fallback: <function= without a preceding <tool_call>
            (ParserState.CONTENT, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_PREAMBLE, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
            (ParserState.TOOL_PREAMBLE, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (),
            ),
            (ParserState.TOOL_NAME, "CLOSE_ANGLE"): Transition(
                ParserState.TOOL_ARGS,
                (),
            ),
            # Malformed: </function> while still in TOOL_NAME (no closing >)
            (ParserState.TOOL_NAME, "FUNC_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
            # regression issue 58227
            # <function=...</tool_call>
            # function name is not closed, go to content
            (ParserState.TOOL_NAME, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
            # regression issue 58227
            # <function=...<tool_call>
            # unclosed tool call followed by another tool call
            (ParserState.TOOL_NAME, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            # regression issue 58227
            # <function=...<function=
            # unclosed function name followed by another function name
            (ParserState.TOOL_NAME, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            (ParserState.TOOL_ARGS, "FUNC_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.ARG_VALUE_CHUNK, EventType.TOOL_CALL_END),
            ),
            # Consecutive tool call without closing </function>
            (ParserState.TOOL_ARGS, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            # regression issue 58227
            # <function=abc>...<function=
            (ParserState.TOOL_ARGS, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            (ParserState.TOOL_ARGS, "PARAM_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.ARG_VALUE_CHUNK,),
            ),
            (ParserState.TOOL_ARGS, "PARAM_END"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.ARG_VALUE_CHUNK,),
            ),
            (ParserState.TOOL_BETWEEN, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
            # Consecutive tool call without closing </tool_call>
            (ParserState.TOOL_BETWEEN, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_BETWEEN, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
        },
        arg_converter=_qwen3_arg_converter,
        arg_value_extender=_qwen3_arg_value_extender,
        stream_arg_deltas=True,
        strip_trailing_reasoning_whitespace=False,
        tool_args_json=False,
        validate_tool_preamble=True,
        guard_literal_tool_markers=True,
    )


class Qwen3Parser(ParserEngine):
    """Qwen3 parser: ``<think>``/``</think>`` reasoning +
    ``<tool_call>`` XML tool calls in a single engine.

    - ``<tool_call>`` as implicit reasoning end (a grammar transition, so it
      also feeds ``is_reasoning_end`` and the structured-output gate)

    Subclasses that share the grammar but differ only in the four wrapper
    token strings (reasoning + tool-call) override the class attributes
    below; everything else is inherited unchanged.
    """

    CONFIG_NAME = "qwen3"
    THINK_START = THINK_START
    THINK_END = THINK_END
    TOOL_START = TOOL_CALL_START
    TOOL_END = TOOL_CALL_END
    TURN_BOUNDARIES: frozenset[str] = CHATML_TURN_BOUNDARIES

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        chat_kwargs = kwargs.get("chat_template_kwargs", {}) or {}
        self.thinking_enabled = chat_kwargs.get("enable_thinking", True)
        if "parser_engine_config" not in kwargs:
            parser_engine_config = qwen3_config(
                thinking=self.thinking_enabled,
                name=self.CONFIG_NAME,
                think_start=self.THINK_START,
                think_end=self.THINK_END,
                tool_start=self.TOOL_START,
                tool_end=self.TOOL_END,
                turn_boundary_tokens=self.TURN_BOUNDARIES,
            )
            if self.CONFIG_NAME == "qwen3":
                parser_engine_config = replace(
                    parser_engine_config,
                    defer_reasoning_tool_start=self.thinking_enabled,
                )
            kwargs["parser_engine_config"] = parser_engine_config
        super().__init__(
            tokenizer,
            tools,
            **kwargs,
        )
        # Each streaming conversion resumes after the last closed parameter.
        if self._arg_converter is _qwen3_arg_converter:
            closed = _ClosedParams()
            self._arg_converter = functools.partial(_qwen3_arg_converter, closed=closed)
            self._arg_value_extender = functools.partial(
                _qwen3_arg_value_extender, closed=closed
            )
        if self.parser_engine_config.defer_reasoning_tool_start:
            self._engine.defer_reasoning_tool_start = False
        self._chat_tool_name_passthrough = False
        self._schema_arguments_strict = False
        self._invalid_argument_slots = set()
        self._schema_catalog = None
        self._argument_schemas = {}

    def _check_skip_tool_parsing(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> None:
        super()._check_skip_tool_parsing(request)
        # Responses consumers execute completed function-call items. Buffer XML
        # arguments there until the call closes, so an unfinished parameter is
        # never presented as a complete JSON value. Keep Chat Completions' v0.31
        # incremental argument contract, including pre-parameter-end deltas.
        from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

        self._stream_arg_deltas = (
            self.parser_engine_config.stream_arg_deltas
            and not isinstance(request, ResponsesRequest)
        )
        # Preserve Chat Completions' pre-patch-19 tool-name contract: the
        # client receives an unoffered name and can reject/recover the call.
        # Responses retains its explicit failure policy. Keep this per-parser,
        # never mutate the cached configuration shared by concurrent requests.
        self._schema_arguments_strict = isinstance(request, ResponsesRequest)
        self._chat_tool_name_passthrough = (
            self.parser_engine_config.name == "qwen3"
            and not isinstance(request, ResponsesRequest)
        )

    def _resolve_tool_name(self, name: str) -> str | None:
        resolved = super()._resolve_tool_name(name)
        if resolved is not None:
            return resolved
        if self._chat_tool_name_passthrough:
            stripped = name.strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", stripped):
                # Preserve the actual name; never map unknown tools to an
                # offered shell/file tool. Known aliases were resolved above.
                return stripped
        return None

    def _reset(self, initial_state=None) -> None:
        super()._reset(initial_state=initial_state)
        self._invalid_argument_slots = set()

    @property
    def has_invalid_tool_arguments(self):
        return bool(self._invalid_argument_slots)

    def _schema_for_tool(self, name):
        if self.parser_engine_config.name != "qwen3":
            return None
        from vllm.parser.engine.argument_validation import find_parameters
        if self._schema_catalog is not self._tools:
            self._schema_catalog = self._tools
            self._argument_schemas = {}
        if name not in self._argument_schemas:
            self._argument_schemas[name] = find_parameters(self._tools, name)
        return self._argument_schemas[name]

    def _normalize_tool_arguments(self, value, name, idx):
        from vllm.parser.engine.argument_validation import InvalidToolArguments, validate_or_unwrap
        schema = self._schema_for_tool(name)
        if schema is None:
            return value
        try:
            return validate_or_unwrap(value, schema)
        except InvalidToolArguments:
            if not self._schema_arguments_strict:
                # Chat clients retain their previous argument-error/recovery path.
                return value
            self._invalid_argument_slots.add(idx)
            self._tool_slots[idx].rejection_logged = True
            return None

    def _arguments_block_emission(self, idx):
        return idx in self._invalid_argument_slots

    def _skip_incomplete_tool_slot(self, idx):
        slot = self._tool_slots[idx]
        return self._arguments_block_emission(idx) or (
            self._schema_arguments_strict and not slot.closed_explicitly
            and self._schema_for_tool(slot.name) is not None
        )

    def _buffer_ambiguous_arguments(self, idx, value):
        # Normal Chat calls keep incremental arguments. Only a possible wrapper
        # waits for closure, since emitted argument bytes cannot be rewritten.
        slot = self._tool_slots[idx]
        if self._schema_for_tool(slot.name) is None:
            return False
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return False
        return isinstance(parsed, dict) and set(parsed) == {"arguments"}

    def _emit_name_delta(self, idx, deltas, name):
        slot = self._tool_slots[idx]
        resolved = self._resolve_tool_name(name or "") or name or ""
        if (self._schema_arguments_strict and not slot.closed_explicitly
                and self._schema_for_tool(resolved) is not None):
            return
        return super()._emit_name_delta(idx, deltas, name)

    def _handle_tool_end(self, event, deltas):
        idx = event.tool_index
        if idx >= len(self._tool_slots):
            return
        slot = self._tool_slots[idx]
        slot.closed_explicitly = slot.closed_explicitly or event.value in (
            self.parser_engine_config.terminals.get("FUNC_END"),
            self.parser_engine_config.terminals.get("TOOL_END"),
        )
        name = self._resolve_tool_name(slot.name or self._try_extract_name(idx) or "")
        if (self._schema_arguments_strict and not slot.closed_explicitly
                and self._schema_for_tool(name or "") is not None):
            return
        return super()._handle_tool_end(event, deltas)

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        if not self.parser_engine_config.defer_reasoning_tool_start:
            return
        prompt_has_open_think = False
        for token_id in reversed(prompt_token_ids):
            if token_id in self._turn_boundary_token_ids:
                break
            if token_id in self._reasoning_end_token_ids:
                break
            if token_id == self._reasoning_start_token_id:
                prompt_has_open_think = True
                break
        self._engine.defer_reasoning_tool_start = prompt_has_open_think
        self._streaming_initialized = True

    def _single_pass_parse(self, text: str, token_ids: Sequence[int], initial_state=None):
        previous = self._engine.defer_reasoning_tool_start
        self._engine.defer_reasoning_tool_start = bool(
            self.parser_engine_config.defer_reasoning_tool_start
        )
        try:
            return super()._single_pass_parse(text, token_ids, initial_state)
        finally:
            self._engine.defer_reasoning_tool_start = previous

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        if not self.thinking_enabled:
            return None, model_output
        previous = self._engine.defer_reasoning_tool_start
        self._engine.defer_reasoning_tool_start = bool(
            self.parser_engine_config.defer_reasoning_tool_start
        )
        try:
            return super().extract_reasoning(model_output, request)
        finally:
            self._engine.defer_reasoning_tool_start = previous
