"""One agent = one Claude Agent SDK session. This module is the only place
that talks to the SDK.

What each session is given (Agent SDK docs + ``claude-agent-sdk`` 0.2.190):

* ``system_prompt=<str>``: only the role contract; nothing from Claude Code.
* ``tools=["Skill"]``: the Skill tool is the ONLY built-in in the model's
  context (no shell, file or web access). With an explicit ``tools`` list
  the docs require ``"Skill"`` in it for skills to be invocable.
* ``skills=[...]``: the role's skills and no others. Per the SDK docs
  ("Allow only specific skills") the model is not shown unlisted skills and
  the Skill tool rejects them; the ``init`` message lists every discovered
  skill regardless, so the listing is not evidence of the filter. What this
  system can prove is the hook: a skill that is not the role's is denied at
  call time.
* ``setting_sources=["project"]`` with ``cwd=agent_workspace/``: the one
  source that discovers ``.claude/skills`` and loads the workspace's
  ``CLAUDE.md`` (the SDK's project-memory mechanism). ``"user"`` and
  ``"local"`` are never loaded, so nothing under ``~/.claude`` (settings,
  CLAUDE.md, rules, personal skills) reaches an agent. See ``skills.py`` for
  the directory-walk caveat and the fail-closed preflight.
* ``env``: ``CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`` (auto memory lives under
  ``~/.claude/projects`` and is read regardless of setting sources),
  ``ENABLE_CLAUDEAI_MCP_SERVERS=false``, ``ENABLE_TOOL_SEARCH=false``,
  ``CLAUDE_CODE_DISABLE_BUNDLED_SKILLS=1`` (env-vars reference: "bundled
  skills and workflows are removed entirely").
* credentials: ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN`` are removed
  from this process's environment while a session runs unless
  ``RunConfig.use_api_key_from_env`` is set (``options.env`` can override a
  variable but cannot delete one, and the child inherits ``os.environ``).
* isolation, observed and fail-closed. Before each session the CLI itself
  is asked what such a session has in context
  (``ClaudeSDKClient.get_context_usage()``, no prompt sent): every
  instruction file loaded must be inside the workspace and every skill in
  the model's context must be the role's, or the run stops with
  ``IsolationError`` (``session_context`` event per session). Once per run
  an ``isolation`` event records the credential source, the listed skills,
  plugins, slash commands, agents, output style and the instruction files.
* ``mcp_servers={"scm": <in-process server>}`` with only this role's tools,
  ``strict_mcp_config=True``.
* ``allowed_tools`` = the role's read-only tools (pre-approved).
  ``submit_action`` is left out on purpose, so each call to it reaches
  ``can_use_tool``: the checkpoint.
* ``output_format`` = the JSON schema of the role's payload; the validated
  object arrives as ``ResultMessage.structured_output``.

Hooks (callbacks in this process; the Python SDK supports ``PreToolUse``,
``PostToolUse``, ``PostToolUseFailure`` among others, not ``SessionStart``):

``PreToolUse``  ENFORCES: (0) the call cap, which counts EVERY call the
                model makes: tools, skill loads and calls that are denied;
                (1) a tool that is not this role's is denied;
                (2) a skill that is not this role's is denied; (3) a domain
                tool is denied until the skill that governs it has been
                loaded in this session. OBSERVES:
                ``tool_call`` / ``skill_requested`` trace events.
``PostToolUse`` OBSERVES: ``tool_result``; records ``skill_loaded`` (agent,
                skill, when, SHA-256 / length / short text of the Skill
                tool's response, SHA-256 of the SKILL.md on disk) and marks
                the skill as loaded for (3).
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
import contextlib
import dataclasses
import hashlib
import inspect
import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator

from claude_agent_sdk import (
    AssistantMessage, CanUseToolShadowedWarning, ClaudeAgentOptions, ClaudeSDKClient,
    ClaudeSDKError, CLINotFoundError, HookMatcher, ResultMessage, SystemMessage, TextBlock,
    ThinkingBlock, ToolAnnotations, ToolUseBlock, create_sdk_mcp_server, query, tool,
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
               "ENABLE_CLAUDEAI_MCP_SERVERS": "false", "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS": "1"}
#: Variables that make the CLI bill an API key instead of the logged-in
#: subscription. Removed from the child's environment unless opted in.
CREDENTIAL_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
#: Seconds the CLI is given to say which instruction files it loaded.
_PROBE_TIMEOUT_S = 60.0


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
    #: Multiple of ``RunConfig.session_timeout_s`` this session may run for
    #: (the single-LLM session does several sessions' work).
    timeout_factor: float = 1.0

    @property
    def call_cap(self) -> int:
        """Every call the model makes counts: tools, one load per skill, and
        calls that end up denied."""
        return self.max_tool_calls + len(self.skills)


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


#: A Skill tool response up to this many characters is kept verbatim in the
#: trace (the live CLI answers with a short acknowledgement, not the skill's
#: body); a longer one is recorded by hash and length only.
_RESPONSE_KEPT_CHARS = 300


def _digest(response: Any) -> tuple[str, int, str | None]:
    """SHA-256, length and (when short) the text of a tool response."""
    text = response if isinstance(response, str) else json.dumps(response, sort_keys=True,
                                                                 default=str)
    return (hashlib.sha256(text.encode("utf-8")).hexdigest(), len(text),
            text if len(text) <= _RESPONSE_KEPT_CHARS else None)


@contextlib.contextmanager
def credential_environment(cfg: RunConfig) -> Iterator[dict[str, Any]]:
    """Run a session without ``CREDENTIAL_ENV`` in the environment the CLI
    inherits, unless the configuration opts in. Yields what was done, by
    variable NAME only; the values are restored afterwards and never logged."""
    present = [name for name in CREDENTIAL_ENV if name in os.environ]
    removed = {} if cfg.use_api_key_from_env else {n: os.environ.pop(n) for n in present}
    try:
        yield {"api_key_env_opt_in": cfg.use_api_key_from_env,
               "env_vars_removed": sorted(removed),
               "env_vars_passed_to_cli": sorted(set(present) - set(removed))}
    finally:
        os.environ.update(removed)


def _portable(path: str) -> str:
    """A path as recorded in a trace: relative to the workspace's parent
    when inside the project, else with the home directory written as ``~``."""
    resolved = Path(path).expanduser().resolve()
    root = AGENT_WORKSPACE.resolve().parent
    if resolved.is_relative_to(root):
        return resolved.relative_to(root).as_posix()
    home = Path.home().resolve()
    return f"~/{resolved.relative_to(home).as_posix()}" if resolved.is_relative_to(home) \
        else resolved.as_posix()


async def sdk_session_context(options: ClaudeAgentOptions) -> dict[str, Any]:
    """Ask the CLI what a session with these options has in its context:
    ``get_context_usage`` (the data behind ``/context``), of which
    ``memoryFiles`` are the instruction files loaded and ``skills`` the
    skills discovered and the ones included in the model's context. No
    prompt is sent, so no model turn is made. The session is the agent's
    own (cwd, setting sources, environment, system prompt, ``tools``,
    ``skills``), without MCP server, hooks or the permission callback."""
    probe = dataclasses.replace(options, mcp_servers={}, hooks=None, can_use_tool=None,
                                output_format=None, allowed_tools=[], max_turns=1)
    async with ClaudeSDKClient(probe) as client:
        return dict(await asyncio.wait_for(client.get_context_usage(), _PROBE_TIMEOUT_S))


async def check_session_context(options: ClaudeAgentOptions, query_fn: Any,
                                spec: AgentSpec) -> dict[str, Any]:
    """What the session really has in context, checked fail-closed:

    * every instruction (memory) file loaded lies inside the workspace;
    * every skill in the model's context is one of this role's.

    ``IsolationError`` otherwise, and also when the CLI cannot be asked: not
    knowing is a reason to stop. With an injected query function that has no
    probe (no CLI runs at all) nothing is checked, and the result says so."""
    probe = getattr(query_fn, "probe_session_context", None)
    if probe is None and query_fn is not query:
        return {"source": "not probed: an injected query function runs no CLI",
                "instruction_files": None, "skills_in_context": None, "skills_discovered": None}
    try:
        usage = await (probe or sdk_session_context)(options)
        files, skills = usage["memoryFiles"], usage.get("skills") or {}
        in_context = [str(s.get("name")) for s in skills.get("skillFrontmatter") or []]
    except Exception as exc:  # noqa: BLE001
        raise IsolationError(f"could not establish what the session loads "
                             f"({type(exc).__name__}: {exc})") from exc
    workspace = AGENT_WORKSPACE.resolve()
    listed = [{"path": _portable(str(f.get("path", ""))), "type": f.get("type"),
               "tokens": f.get("tokens"),
               "inside_workspace": Path(str(f.get("path", ""))).expanduser().resolve()
               .is_relative_to(workspace)} for f in files]
    foreign = [f["path"] for f in listed if not f["inside_workspace"]]
    if foreign:
        raise IsolationError("instruction files from outside agent_workspace/ were loaded "
                             "into the session: " + ", ".join(foreign))
    stray = sorted(set(in_context) - set(spec.skills))
    if stray:
        raise IsolationError(f"skills that are not {spec.name}'s are in its context: "
                             + ", ".join(stray))
    return {"source": "ClaudeSDKClient.get_context_usage()", "instruction_files": listed,
            "skills_in_context": in_context, "skills_discovered": skills.get("totalSkills")}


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
        # (0) Every call counts towards the cap: tools, skill loads, and the
        # calls denied below. A session cannot loop on calls that "don't count".
        state["calls"] += 1
        if state["calls"] > spec.call_cap:
            state["step_cap_hit"] = True
            trace.emit("tool_denied", spec.name, tool=bare_name(name), input=tool_input,
                       tool_use_id=tool_use_id,
                       reason=f"call cap of {spec.call_cap} reached")
            return deny(f"Call cap of {spec.call_cap} reached. Stop calling tools and return "
                        f"status 'escalate' with code tool_failure.")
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
        trace.emit("tool_call", spec.name, tool=bare_name(name), input=tool_input,
                   tool_use_id=tool_use_id)
        return {}

    async def post_tool(input_data: dict[str, Any], tool_use_id: str | None, _ctx: Any) -> dict[str, Any]:
        name = input_data.get("tool_name", "")
        if name == SKILL_TOOL:
            loaded = skill_name(input_data.get("tool_input"))
            if loaded in spec.skills:
                state["skills_loaded"].append(loaded)
                sha, chars, text = _digest(input_data.get("tool_response"))
                # Observed live (CLI 2.1.337): the Skill tool's response is an
                # acknowledgement ({"commandName", "success"}); the body reaches
                # the model outside the hook's view. So the file the CLI reads
                # is fingerprinted too: it pins WHICH text was loaded, though
                # not that the model was shown exactly that.
                body = skill_registry.skill_file(loaded).read_bytes()
                trace.emit("skill_loaded", spec.name, skill=loaded, phase=spec.phase,
                           tool_use_id=tool_use_id, response_sha256=sha, response_chars=chars,
                           response_text=text,
                           skill_file_sha256=hashlib.sha256(body).hexdigest(),
                           skill_file_bytes=len(body))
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
    state: dict[str, Any] = {"calls": 0, "tool_calls": 0, "step_cap_hit": False,
                             "skills_loaded": []}
    limit_s = cfg.session_timeout_s * spec.timeout_factor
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
               max_tool_calls=spec.max_tool_calls, call_cap=spec.call_cap, timeout_s=limit_s,
               prompt=prompt)
    structured, subtype, error, kind, got_result = None, None, None, None, False
    first_of_run = not any(e["type"] == "isolation" for e in trace.events)
    with contextlib.ExitStack() as stack:
        credentials = stack.enter_context(credential_environment(cfg))
        # Before any model turn of this session: what does a session with
        # these options really load? A foreign instruction file or a skill
        # that is not this role's stops the run here (IsolationError goes up
        # to the orchestrator, which ends the run with the error).
        try:
            context = await check_session_context(options, query_fn, spec)
        except IsolationError as exc:
            trace.emit("isolation", spec.name, passed=False, error=str(exc),
                       credential=credentials)
            raise
        trace.emit("session_context", spec.name, phase=spec.phase, **context)
        toolbox.enter(spec.name, spec.phase)
        gate.human_wait_s = 0.0
        started = time.monotonic()
        stack.enter_context(warnings.catch_warnings())
        warnings.simplefilter("ignore", CanUseToolShadowedWarning)
        try:
            stream = query_fn(prompt=_one_message(prompt), options=options)
            async for message in _messages(stream, limit_s=limit_s, started=started, gate=gate):
                if isinstance(message, SystemMessage) and message.subtype == "init":
                    d = message.data
                    trace.emit("session_init", spec.name, model=d.get("model"),
                               tools=d.get("tools"), mcp_servers=d.get("mcp_servers"),
                               skills=d.get("skills"), plugins=d.get("plugins"),
                               session_id=d.get("session_id"),
                               claude_code_version=d.get("claude_code_version"),
                               permission_mode=d.get("permissionMode"),
                               api_key_source=d.get("apiKeySource"))
                    if first_of_run and not any(e["type"] == "isolation" for e in trace.events):
                        own = set(skill_registry.ALL_SKILLS)
                        trace.emit(
                            "isolation", spec.name, passed=True,
                            credential={"api_key_source": d.get("apiKeySource"), **credentials},
                            setting_sources=list(options.setting_sources or []),
                            cwd=_portable(str(options.cwd)),
                            claude_code_version=d.get("claude_code_version"),
                            skills_listed=d.get("skills"),
                            skills_listed_not_ours=sorted(set(d.get("skills") or []) - own),
                            skills_allowed_this_session=list(spec.skills),
                            plugins=d.get("plugins"), slash_commands=d.get("slash_commands"),
                            agents=d.get("agents"), output_style=d.get("output_style"),
                            instruction_files=context["instruction_files"],
                            skills_in_context=context["skills_in_context"],
                            skills_discovered=context["skills_discovered"],
                            context_source=context["source"])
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
            toolbox.leave()
    if error is None and not got_result:
        error, kind = ("the message stream ended without a result message (the CLI process "
                       "stopped early)"), "transport"
    usage.wall_clock_s = round(time.monotonic() - started - gate.human_wait_s, 3)
    usage.tool_calls = state["tool_calls"]
    if state["step_cap_hit"]:
        error = error or f"call cap of {spec.call_cap} reached"
    trace.emit("agent_end", spec.name, phase=spec.phase, result_subtype=subtype, error=error,
               error_kind=kind if error else None, skills_loaded=list(state["skills_loaded"]),
               human_wait_s=round(gate.human_wait_s, 3), usage=usage.model_dump())
    return SessionOutcome(structured if error is None else None, subtype, error,
                          state["step_cap_hit"], usage, kind if error else None,
                          tuple(state["skills_loaded"]))
