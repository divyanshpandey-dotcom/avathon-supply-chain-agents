"""One agent = one Claude Agent SDK session. This module is the only place
that talks to the SDK.

What each session is given (Agent SDK docs + ``claude-agent-sdk`` 0.2.190):

* ``system_prompt=<str>``: only the role contract; nothing from Claude Code.
* ``tools=["Skill"]``: the Skill tool is the ONLY built-in in the model's
  context (no shell, file or web access). With an explicit ``tools`` list
  the docs require ``"Skill"`` in it for skills to be invocable.
* ``skills=[...]``: the role's skills and no others.
* ``setting_sources=["project"]`` with ``cwd=agent_workspace/``: the one
  source that discovers ``.claude/skills`` and loads the workspace's
  ``CLAUDE.md`` (the SDK's project-memory mechanism). ``"user"`` and
  ``"local"`` are never loaded, so nothing under ``~/.claude`` (settings,
  CLAUDE.md, rules, personal skills) reaches an agent. See ``skills.py`` for
  the directory-walk caveat and the fail-closed preflight.
* ``env``: ``CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`` (auto memory lives under
  ``~/.claude/projects`` and is read regardless of setting sources),
  ``ENABLE_CLAUDEAI_MCP_SERVERS=false``, ``ENABLE_TOOL_SEARCH=false``.
* ``mcp_servers={"scm": <in-process server>}`` with only this role's tools,
  ``strict_mcp_config=True``.
* ``allowed_tools`` = the role's read-only tools (pre-approved).
  ``submit_action`` is left out on purpose, so each call to it reaches
  ``can_use_tool``: the checkpoint.
* ``output_format`` = the JSON schema of the role's payload; the validated
  object arrives as ``ResultMessage.structured_output``.

Hooks (callbacks in this process; the Python SDK supports ``PreToolUse``,
``PostToolUse``, ``PostToolUseFailure`` among others, not ``SessionStart``):

``PreToolUse``  ENFORCES: (1) a tool that is not this role's is denied;
                (2) a skill that is not this role's is denied; (3) a domain
                tool is denied until the skill that governs it has been
                loaded in this session; (4) the tool-call cap. OBSERVES:
                ``tool_call`` / ``skill_requested`` trace events.
``PostToolUse`` OBSERVES: ``tool_result``; records ``skill_loaded`` (agent,
                skill, when) and marks the skill as loaded for (3).
``PostToolUseFailure`` OBSERVES: ``tool_failure``.

The hooks decide nothing about a hand-off's content: that is the
validator's job, after the session. The matchers are registered with
``on_failure="block"`` where the SDK supports it, so a crashing guard denies
instead of letting the call through.

Failure handling: a wall-clock limit per session (time at the human prompt
excluded), a stream that ends without a result message is a transport fault
(not a schema failure), and transport faults are classified so the caller
can retry them when nothing was committed.

``query_fn`` is injectable so the test-suite can drive the same code with a
fake that needs no credentials.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import warnings
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable

from claude_agent_sdk import (
    AssistantMessage, CanUseToolShadowedWarning, ClaudeAgentOptions, ClaudeSDKError,
    CLINotFoundError, HookMatcher, ResultMessage, SystemMessage, TextBlock, ThinkingBlock,
    ToolAnnotations, ToolUseBlock, create_sdk_mcp_server, query, tool,
)
from pydantic import BaseModel

from scm_agents import skills as skill_registry
from scm_agents.approval import ApprovalGate
from scm_agents.config import AGENT_WORKSPACE, TURN_SLACK, RunConfig
from scm_agents.schemas import AgentUsage, output_schema
from scm_agents.skills import SKILL_TOOL, TOOL_SKILL
from scm_agents.toolbox import MCP_SERVER, TOOL_SPECS, Toolbox, bare_name, fq_name
from scm_agents.trace import TraceWriter

STRUCTURED_OUTPUT_TOOL = "StructuredOutput"
QueryFn = Callable[..., AsyncIterator[Any]]
#: How often a running session is checked against its wall-clock limit.
_POLL_S = 0.2
SESSION_ENV = {"ENABLE_TOOL_SEARCH": "false", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
               "ENABLE_CLAUDEAI_MCP_SERVERS": "false"}


class IsolationError(RuntimeError):
    """A session would load instructions from outside the workspace."""


@dataclass(frozen=True)
class AgentSpec:
    """Everything that distinguishes one agent session from another."""

    name: str
    phase: str
    system_prompt: str
    tool_names: tuple[str, ...]
    output_model: type[BaseModel]
    model: str
    max_tool_calls: int
    #: Skills this session may load (``ClaudeAgentOptions.skills``).
    skills: tuple[str, ...] = ()


@dataclass
class SessionOutcome:
    structured: dict[str, Any] | None
    result_subtype: str | None
    error: str | None
    step_cap_hit: bool
    usage: AgentUsage
    #: None | ``transport`` (retryable) | ``timeout`` (retryable) | ``session``
    error_kind: str | None = None
    skills_loaded: tuple[str, ...] = ()


def build_sdk_tools(toolbox: Toolbox, names: tuple[str, ...]) -> list[Any]:
    """In-process SDK tools for ``names``, each a thin shell over ``Toolbox.call``."""
    built = []
    for name in names:
        spec = TOOL_SPECS[name]

        async def handler(args: dict[str, Any], _name: str = name) -> dict[str, Any]:
            text, ok = toolbox.call_json(_name, args)
            result: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
            if not ok:
                result["is_error"] = True     # typed error body, flagged as a failed call
            return result

        built.append(tool(spec.name, spec.description, spec.input_schema,
                          annotations=ToolAnnotations(
                              readOnlyHint=spec.read_only, destructiveHint=not spec.read_only,
                              openWorldHint=False))(handler))
    return built


def _tool_text(response: Any) -> Any:
    """Best-effort decode of a hook's ``tool_response`` into the tool's JSON."""
    text = response
    if isinstance(response, dict) and "content" in response:
        text = response["content"]
    if isinstance(text, list):
        text = "".join(b.get("text", "") for b in text if isinstance(b, dict))
    if isinstance(text, str):
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text


def skill_name(tool_input: Any) -> str:
    """Name of the skill a ``Skill`` tool call asks for."""
    data = tool_input if isinstance(tool_input, dict) else {}
    return str(data.get("skill") or data.get("name") or data.get("command") or "").lstrip("/")


def _matcher(hook: Any) -> HookMatcher:
    """A matcher for every tool; a crashing callback blocks the call when the
    installed SDK supports ``on_failure`` (0.2.177+)."""
    if "on_failure" in inspect.signature(HookMatcher).parameters:
        return HookMatcher(matcher=None, hooks=[hook], on_failure="block")
    return HookMatcher(matcher=None, hooks=[hook])


def build_options(spec: AgentSpec, sdk_tools: list[Any], trace: TraceWriter, gate: ApprovalGate,
                  cfg: RunConfig, state: dict[str, Any]) -> ClaudeAgentOptions:
    allowed = {fq_name(n) for n in spec.tool_names}

    def deny(reason: str) -> dict[str, Any]:
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                       "permissionDecision": "deny",
                                       "permissionDecisionReason": reason}}

    async def pre_tool(input_data: dict[str, Any], tool_use_id: str | None, _ctx: Any) -> dict[str, Any]:
        name, tool_input = input_data.get("tool_name", ""), input_data.get("tool_input")
        if name == STRUCTURED_OUTPUT_TOOL:      # the SDK's own final-answer mechanism
            return {}
        if name == SKILL_TOOL:
            wanted = skill_name(tool_input)
            if wanted not in spec.skills:
                trace.emit("tool_denied", spec.name, tool=SKILL_TOOL, input=tool_input,
                           tool_use_id=tool_use_id, reason="not one of this agent's skills")
                return deny(f"Skill {wanted!r} is not one of your skills.")
            trace.emit("skill_requested", spec.name, skill=wanted, phase=spec.phase,
                       tool_use_id=tool_use_id)
            return {}
        if name not in allowed:
            trace.emit("tool_denied", spec.name, tool=name, input=tool_input,
                       tool_use_id=tool_use_id, reason="not one of this agent's tools")
            return deny(f"{name} is not one of your tools.")
        needed = TOOL_SKILL.get(bare_name(name))
        if needed in spec.skills and needed not in state["skills_loaded"]:
            trace.emit("tool_denied", spec.name, tool=bare_name(name), input=tool_input,
                       tool_use_id=tool_use_id,
                       reason=f"skill {needed} has not been loaded in this session")
            return deny(f"Load the skill {needed} with the Skill tool before calling "
                        f"{bare_name(name)}.")
        state["tool_calls"] += 1
        if state["tool_calls"] > spec.max_tool_calls:
            state["step_cap_hit"] = True
            trace.emit("tool_denied", spec.name, tool=bare_name(name), input=tool_input,
                       tool_use_id=tool_use_id,
                       reason=f"tool-call cap of {spec.max_tool_calls} reached")
            return deny(f"Tool-call cap of {spec.max_tool_calls} reached. Stop calling tools "
                        f"and return status 'escalate' with code tool_failure.")
        trace.emit("tool_call", spec.name, tool=bare_name(name), input=tool_input,
                   tool_use_id=tool_use_id)
        return {}

    async def post_tool(input_data: dict[str, Any], tool_use_id: str | None, _ctx: Any) -> dict[str, Any]:
        name = input_data.get("tool_name", "")
        if name == SKILL_TOOL:
            loaded = skill_name(input_data.get("tool_input"))
            if loaded in spec.skills:
                state["skills_loaded"].append(loaded)
                trace.emit("skill_loaded", spec.name, skill=loaded, phase=spec.phase,
                           tool_use_id=tool_use_id)
        elif name != STRUCTURED_OUTPUT_TOOL:
            trace.emit("tool_result", spec.name, tool=bare_name(name), tool_use_id=tool_use_id,
                       duration_ms=input_data.get("duration_ms"),
                       result=_tool_text(input_data.get("tool_response")))
        return {}

    async def post_tool_failure(input_data: dict[str, Any], tool_use_id: str | None, _ctx: Any) -> dict[str, Any]:
        trace.emit("tool_failure", spec.name, tool=bare_name(input_data.get("tool_name", "")),
                   tool_use_id=tool_use_id, error=_tool_text(input_data.get("error")))
        return {}

    server = create_sdk_mcp_server(MCP_SERVER, "1.0.0", sdk_tools)
    return ClaudeAgentOptions(
        system_prompt=spec.system_prompt,
        model=spec.model,
        tools=[SKILL_TOOL] if spec.skills else [],
        skills=list(spec.skills),
        mcp_servers={MCP_SERVER: server},
        strict_mcp_config=True,
        setting_sources=["project"],
        allowed_tools=sorted(fq_name(n) for n in spec.tool_names if TOOL_SPECS[n].read_only),
        permission_mode="default",
        can_use_tool=gate.can_use_tool,
        hooks={
            "PreToolUse": [_matcher(pre_tool)],
            "PostToolUse": [_matcher(post_tool)],
            "PostToolUseFailure": [_matcher(post_tool_failure)],
        },
        output_format={"type": "json_schema", "schema": output_schema(spec.output_model)},
        max_turns=spec.max_tool_calls + len(spec.skills) + TURN_SLACK,
        max_budget_usd=cfg.max_budget_usd,
        env=dict(SESSION_ENV),
        cwd=AGENT_WORKSPACE,
    )


async def _one_message(prompt: str) -> AsyncIterator[dict[str, Any]]:
    """Streaming-input form of a single user prompt (the documented shape for
    sessions that use ``can_use_tool``)."""
    yield {"type": "user", "message": {"role": "user", "content": prompt}}


async def _messages(stream: AsyncIterator[Any], *, limit_s: float, started: float,
                    gate: ApprovalGate) -> AsyncIterator[Any]:
    """Yield the stream's messages; raise ``TimeoutError`` once the session
    has run longer than ``limit_s``, not counting time at the human prompt."""
    iterator = stream.__aiter__()
    try:
        while True:
            pending = asyncio.ensure_future(iterator.__anext__())
            while True:
                done, _ = await asyncio.wait({pending}, timeout=min(_POLL_S, limit_s / 2))
                if done:
                    break
                if time.monotonic() - started - gate.waited() > limit_s:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                    raise TimeoutError(f"session exceeded its wall-clock limit of {limit_s:g} s")
            try:
                yield pending.result()
            except StopAsyncIteration:
                return
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await asyncio.gather(close(), return_exceptions=True)


async def run_session(spec: AgentSpec, prompt: str, *, toolbox: Toolbox, trace: TraceWriter,
                      gate: ApprovalGate, cfg: RunConfig,
                      query_fn: QueryFn | None = None) -> SessionOutcome:
    """Run one session to its result and return the structured answer + usage."""
    problems = skill_registry.isolation_problems()
    if problems:
        raise IsolationError("refusing to start an agent session: " + "; ".join(problems))
    query_fn = query_fn or query
    state: dict[str, Any] = {"tool_calls": 0, "step_cap_hit": False, "skills_loaded": []}
    usage = AgentUsage(agent=spec.name, model=spec.model, sessions=1)
    with warnings.catch_warnings():
        # Intended: read-only tools are pre-approved and skip can_use_tool;
        # only submit_action must reach the callback.
        warnings.simplefilter("ignore", CanUseToolShadowedWarning)
        sdk_tools = build_sdk_tools(toolbox, spec.tool_names)
        options = build_options(spec, sdk_tools, trace, gate, cfg, state)
    # Test seam: a fake query function is told which session it is playing
    # and is handed the same tool objects the in-process server serves.
    bind = getattr(query_fn, "bind_session", None)
    if bind is not None:
        bind(spec, sdk_tools)
    trace.emit("agent_start", spec.name, phase=spec.phase, model=spec.model,
               tools=list(spec.tool_names), skills=list(spec.skills),
               max_tool_calls=spec.max_tool_calls, timeout_s=cfg.session_timeout_s, prompt=prompt)
    toolbox.current_agent = spec.name
    gate.human_wait_s = 0.0
    structured, subtype, error, kind, got_result = None, None, None, None, False
    started = time.monotonic()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CanUseToolShadowedWarning)
            stream = query_fn(prompt=_one_message(prompt), options=options)
            async for message in _messages(stream, limit_s=cfg.session_timeout_s,
                                           started=started, gate=gate):
                if isinstance(message, SystemMessage) and message.subtype == "init":
                    d = message.data
                    trace.emit("session_init", spec.name, model=d.get("model"),
                               tools=d.get("tools"), mcp_servers=d.get("mcp_servers"),
                               skills=d.get("skills"), plugins=d.get("plugins"),
                               session_id=d.get("session_id"),
                               claude_code_version=d.get("claude_code_version"),
                               permission_mode=d.get("permissionMode"))
                elif isinstance(message, AssistantMessage):
                    blocks: list[dict[str, Any]] = []
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            blocks.append({"type": "text", "text": block.text})
                        elif isinstance(block, ThinkingBlock):
                            blocks.append({"type": "thinking", "chars": len(block.thinking),
                                           "text": block.thinking})
                        elif isinstance(block, ToolUseBlock):
                            blocks.append({"type": "tool_use", "id": block.id,
                                           "name": bare_name(block.name), "input": block.input})
                    trace.emit("assistant", spec.name, blocks=blocks, usage=message.usage,
                               error=message.error)
                elif isinstance(message, ResultMessage):
                    got_result, subtype = True, message.subtype
                    u = message.usage or {}
                    usage.num_turns = message.num_turns
                    usage.input_tokens = int(u.get("input_tokens") or 0)
                    usage.output_tokens = int(u.get("output_tokens") or 0)
                    usage.cache_creation_input_tokens = int(u.get("cache_creation_input_tokens") or 0)
                    usage.cache_read_input_tokens = int(u.get("cache_read_input_tokens") or 0)
                    usage.cost_usd = float(message.total_cost_usd or 0.0)
                    usage.api_duration_s = round(message.duration_api_ms / 1000, 3)
                    if message.is_error or message.subtype != "success":
                        error, kind = (f"session ended with {message.subtype}: "
                                       f"{message.errors or message.result or ''}").strip(), "session"
                    elif message.structured_output is None:
                        error, kind = "session succeeded but returned no structured output", "session"
                    else:
                        structured = message.structured_output
    except TimeoutError as exc:
        error, kind = str(exc), "timeout"
    except CLINotFoundError as exc:               # not transient: nothing to retry into
        error, kind = f"{type(exc).__name__}: {exc}", "session"
    except ClaudeSDKError as exc:                 # connection / process / decode fault
        error, kind = error or f"{type(exc).__name__}: {exc}", "transport"
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed
        error, kind = error or f"{type(exc).__name__}: {exc}", "session"
    finally:
        toolbox.current_agent = None
    if error is None and not got_result:
        error, kind = ("the message stream ended without a result message (the CLI process "
                       "stopped early)"), "transport"
    usage.wall_clock_s = round(time.monotonic() - started - gate.human_wait_s, 3)
    usage.tool_calls = state["tool_calls"]
    if state["step_cap_hit"]:
        error = error or f"tool-call cap of {spec.max_tool_calls} reached"
    trace.emit("agent_end", spec.name, phase=spec.phase, result_subtype=subtype, error=error,
               error_kind=kind if error else None, skills_loaded=list(state["skills_loaded"]),
               human_wait_s=round(gate.human_wait_s, 3), usage=usage.model_dump())
    return SessionOutcome(structured if error is None else None, subtype, error,
                          state["step_cap_hit"], usage, kind if error else None,
                          tuple(state["skills_loaded"]))
