"""Typed messages passed between agents.

Two layers:

* **Payloads** (``SignalPayload``, ``RiskPayload``, ``PlanPayload``,
  ``CommitPayload``) are what a model produces. Each agent's final answer is
  constrained to the payload's JSON schema by the SDK and then validated here
  with Pydantic.
* **Envelope** (``AgentMessage``) is added by the orchestrator, never by a
  model: run id, message id, sender, receiver, timestamp. A model therefore
  cannot mis-state who it is or which run it belongs to.

Factual claims that rest on a tool result carry its ``evidence_id``; the
validator looks each one up in the run's evidence ledger and compares values,
so a claim with no real tool result behind it is detectable. (Prose fields,
``summary``, ``rationale``, ``reasoning``, ``approval_brief``, are not
evidence-checked.)

Besides the four hand-offs there are three message kinds that carry the
*interaction* between participants:

* ``revision_request`` (validator -> the agent whose hand-off it rejected),
* ``challenge`` (Risk Assessor -> Signal Monitor),
* ``challenge_reply`` (Signal Monitor -> Risk Assessor).

Version history: 1.0 first live runs; 1.1 added ``entity.reference`` and two
delay bases; 2.0 added the three interaction messages,
``delay.other_durations``, ``assessment.reasoning``, the planner's
``alternatives_considered`` / ``approval_brief``, ``decided_by`` on approval
decisions, and the delivered / claimed split of ``RunResult``; 2.1 (this
file) added the ``equivalent`` role of ``delay.other_durations`` (additive:
every 2.0 message is a valid 2.1 message).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "2.1"

EntityType = Literal["supplier", "port", "region"]
Status = Literal["ok", "escalate"]
OptionName = Literal["expedite", "alternate_supplier", "wait"]
Outcome = Literal["mitigate", "monitor", "no_exposure", "escalate"]
Severity = Literal["none", "low", "medium", "high"]
EscalationCode = Literal[
    "unknown_entity",        # the named entity is not in the supplier master
    "ambiguous_entity",      # the name fits more than one entity
    "no_delay_stated",       # the notice gives no delay
    "conflicting_delays",    # two delays, neither confirmed as the current one
    "tool_failure",          # a tool kept failing; the agent could not finish
    "inconsistent_input",    # the hand-off received does not hold together
    "other",
]
DelayBasis = Literal[
    "stated_days",           # "10 days", "twenty-two days"
    "stated_weeks",          # weeks or weeks-and-days, converted by duration_to_days
    "date_shift",            # old date -> new date, converted by days_between
    "corrected_figure",      # a superseded figure and a confirmed one; this is the confirmed one
    "stated_hours",          # "72 hours", converted by duration_to_days
    "sum_of_durations",      # two durations that both count, added by sum_durations
]
DurationRole = Literal[
    "superseded",            # a figure the notice itself withdraws in favour of the delay
    "unrelated",             # a duration about something else (an earlier incident, ...)
    "equivalent",            # the SAME delay restated in another unit: "two weeks (14 days)"
]
ChallengeCode = Literal[
    "delay_not_supported",   # the delay does not follow from the quoted words
    "delay_figure_misread",  # the quoted figure is a withdrawn / unrelated / unconfirmed one
    "entity_not_affected",   # the notice says this entity is NOT affected, or names another
    "wrong_entity_type",     # e.g. the notice is about a supplier's port, not the supplier
    "scope_mismatch",        # the order list does not follow from the entity
    "other",
]
ReferenceKind = Literal[
    "po_reference",          # "the supplier of purchase order PO-00431"
    "shipment_reference",    # "the shipper of consignment SHP-00431"
    "sku_primary_supplier",  # "the primary supplier of SKU-0042"
    "port_of_supplier",      # "the port used by X GmbH"
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Escalation(_Strict):
    """Why an agent refuses to proceed and hands the case to a human."""

    code: EscalationCode
    detail: str = Field(description="One or two sentences a human can act on.")


# ---------------------------------------------------------------- signal


class EntityReference(_Strict):
    """How the entity was derived when the notice does not name it."""

    kind: ReferenceKind
    value: str = Field(description="The reference exactly as the notice writes it: the PO id, "
                                   "shipment id or SKU id, or for port_of_supplier the "
                                   "supplier's name.")


class EntityClaim(_Strict):
    """The affected entity and how it was established.

    ``reference`` null: the notice names the entity; ``evidence_id`` cites the
    ``resolve_entity`` result with status ``matched``. ``reference`` set: the
    notice gives only a reference; ``evidence_id`` cites the lookup tool
    result that turned the reference into the entity.
    """

    name_as_written: str = Field(description="The affected entity's name, or the reference "
                                             "phrase, exactly as the notice writes it.")
    entity_type: EntityType
    entity_id: str = Field(description="Canonical id returned by resolve_entity or by the lookup tool.")
    reference: EntityReference | None = Field(
        default=None, description="null when the notice names the entity directly; otherwise "
                                  "the kind of reference and its value.")
    evidence_id: str = Field(
        description="evidence_id of the tool result the entity rests on: resolve_entity "
                    "(status 'matched') for a direct name, the lookup_* tool for a reference.")


class OtherDuration(_Strict):
    """A duration the notice contains that is NOT the delay, and why not."""

    quote: str = Field(description="The words of the notice that contain this duration, "
                                   "copied verbatim.")
    role: DurationRole
    note: str = Field(default="", description="One sentence: why this is not the delay.")


class DelayClaim(_Strict):
    delay_days: int = Field(description="Delay in whole days.")
    quote: str = Field(description="The shortest contiguous span of the notice that states "
                                   "the delay, copied verbatim; it must contain every figure "
                                   "(number with its unit, or both dates) the delay rests on.")
    basis: DelayBasis
    evidence_id: str | None = Field(
        default=None,
        description="evidence_id of duration_to_days (stated_weeks, stated_hours), "
                    "sum_durations (sum_of_durations) or days_between (date_shift); "
                    "otherwise null.")
    other_durations: list[OtherDuration] = Field(
        default_factory=list,
        description="Every other duration (a number of days, weeks or hours) that occurs "
                    "in the notice outside the quote, each with its role. Empty when the "
                    "notice contains no other duration.")


class OrderRef(_Strict):
    po_id: str
    sku_id: str
    supplier_id: str


class SignalPayload(_Strict):
    """Signal Monitor -> Risk Assessor."""

    status: Status
    escalation: Escalation | None = None
    event_id: str
    entity: EntityClaim | None = None
    delay: DelayClaim | None = None
    affected_orders: list[OrderRef] = Field(default_factory=list)
    orders_evidence_id: str | None = Field(
        default=None, description="evidence_id of the find_affected_orders result.")
    summary: str

    @model_validator(mode="after")
    def _coherent(self) -> "SignalPayload":
        if self.status == "ok":
            missing = [n for n in ("entity", "delay", "orders_evidence_id")
                       if getattr(self, n) is None]
            if missing or self.escalation is not None:
                raise ValueError(
                    f"status 'ok' needs entity, delay and orders_evidence_id and no "
                    f"escalation (missing: {missing or 'none'})")
        elif self.escalation is None:
            raise ValueError("status 'escalate' needs an escalation with a code and detail")
        return self


# ------------------------------------------------------------------ risk


class Scope(_Strict):
    """The event every per-order tool call must be made for."""

    entity_type: EntityType
    entity_id: str
    delay_days: int


class RiskAssessment(_Strict):
    po_id: str
    sku_id: str
    at_risk: bool = Field(description="True = stock runs out before the delayed delivery "
                                      "(stock-out); False = delayed arrival only.")
    severity: Severity
    stockout_date: str
    new_eta: str
    days_short: int
    spare_days: int
    evidence_id: str = Field(description="evidence_id of the assess_order_risk result.")
    reasoning: str = Field(
        default="", description="One or two sentences for the planner and the human reviewer: "
                                "why this order is, or is not, a stock-out.")


class SignalChallenge(_Strict):
    """The Risk Assessor's objection to the Signal Monitor's reading."""

    code: ChallengeCode
    disputed: Literal["entity", "delay", "orders"]
    detail: str = Field(description="What is wrong and what the notice supports instead.")
    notice_quote: str = Field(description="The words of the notice the objection rests on, "
                                          "copied verbatim.")


class RiskPayload(_Strict):
    """Risk Assessor -> Mitigation Planner, or (status ``challenge``) back to
    the Signal Monitor."""

    status: Literal["ok", "escalate", "challenge"]
    escalation: Escalation | None = None
    challenge: SignalChallenge | None = None
    scope: Scope
    assessments: list[RiskAssessment] = Field(default_factory=list)
    summary: str

    @model_validator(mode="after")
    def _coherent(self) -> "RiskPayload":
        if (self.status == "escalate") != (self.escalation is not None):
            raise ValueError("escalation must be set exactly when status is 'escalate'")
        if (self.status == "challenge") != (self.challenge is not None):
            raise ValueError("challenge must be set exactly when status is 'challenge'")
        if self.status == "challenge" and self.assessments:
            raise ValueError("a challenge carries no assessments: the scope is disputed")
        return self


# ------------------------------------------- challenge, reply, revision


class ChallengePayload(_Strict):
    """Risk Assessor -> Signal Monitor: the signal is disputed."""

    event_id: str
    challenged_message_id: str
    challenge: SignalChallenge
    summary: str


class ChallengeReplyPayload(_Strict):
    """Signal Monitor -> Risk Assessor: one bounded reply to a challenge."""

    stance: Literal["revise", "defend"]
    reply: str = Field(description="Answer to the objection: what was changed and why, or "
                                   "why the original reading stands.")
    signal: SignalPayload | None = Field(
        default=None, description="The corrected hand-off when stance is 'revise' (it may "
                                  "itself escalate); null when stance is 'defend'.")

    @model_validator(mode="after")
    def _coherent(self) -> "ChallengeReplyPayload":
        if (self.stance == "revise") != (self.signal is not None):
            raise ValueError("signal must be set exactly when stance is 'revise'")
        return self


class Finding(_Strict):
    code: str
    message: str
    subject: str | None = None
    level: Literal["error", "warning"] = "error"


class RevisionRequestPayload(_Strict):
    """Validator -> the agent whose hand-off it rejected."""

    stage: Literal["signal", "risk", "plan"]
    round: int
    max_rounds: int
    rejected_message_id: str
    findings: list[Finding]
    instruction: str


# ------------------------------------------------------------------ plan


class RejectedAlternative(_Strict):
    """An option the tool offered that the planner did not choose."""

    option: OptionName
    supplier_id: str
    total_cost: float
    why_not: str = Field(description="Why it loses to the chosen option.")


class Recommendation(_Strict):
    po_id: str
    sku_id: str
    option: OptionName
    supplier_id: str
    action_cost: float
    total_cost: float
    arrival_date: str
    residual_shortage_days: int = Field(description="Days of stock-out that remain if this "
                                                    "option is taken (0 = none).")
    rationale: str = Field(description="Why this option: what it costs, when it arrives, "
                                       "what shortage remains.")
    alternatives_considered: list[RejectedAlternative] = Field(
        default_factory=list,
        description="Every other option the tool returned for this order, each with the "
                    "reason it loses.")
    approval_brief: str = Field(
        default="", description="Two to four sentences for the human who approves the "
                                "spend: what is at stake, what is proposed, what it costs, "
                                "what happens if it is rejected.")
    evidence_id: str = Field(description="evidence_id of the get_mitigation_options result.")


class PlanPayload(_Strict):
    """Mitigation Planner -> Validator (then the human checkpoint)."""

    status: Status
    escalation: Escalation | None = None
    proposed_outcome: Outcome
    recommendations: list[Recommendation] = Field(default_factory=list)
    summary: str

    @model_validator(mode="after")
    def _coherent(self) -> "PlanPayload":
        if (self.status == "escalate") != (self.escalation is not None):
            raise ValueError("escalation must be set exactly when status is 'escalate'")
        if self.status == "escalate" and self.proposed_outcome != "escalate":
            raise ValueError("status 'escalate' requires proposed_outcome 'escalate'")
        return self


class SubmittedAction(_Strict):
    po_id: str
    option: OptionName
    supplier_id: str
    result: Literal["recorded", "rejected", "failed"]
    detail: str = ""


class CommitPayload(_Strict):
    """Mitigation Planner (commit turn) -> Orchestrator."""

    status: Status
    escalation: Escalation | None = None
    submitted: list[SubmittedAction] = Field(default_factory=list)
    summary: str


class SinglePayload(_Strict):
    """Single-LLM baseline: the same payloads from one session."""

    signal: SignalPayload
    risk: RiskPayload | None = None
    plan: PlanPayload | None = None
    commit: CommitPayload | None = None


# -------------------------------------------------------------- envelope

PAYLOAD_KINDS: dict[type, str] = {
    SignalPayload: "signal", RiskPayload: "risk", PlanPayload: "plan", CommitPayload: "commit",
    ChallengePayload: "challenge", ChallengeReplyPayload: "challenge_reply",
    RevisionRequestPayload: "revision_request",
}
MessageKind = Literal["signal", "risk", "plan", "commit", "challenge", "challenge_reply",
                      "revision_request"]
AnyPayload = (SignalPayload | RiskPayload | PlanPayload | CommitPayload | ChallengePayload
              | ChallengeReplyPayload | RevisionRequestPayload)


class AgentMessage(_Strict):
    """Envelope written by the orchestrator around a validated payload."""

    schema_version: str = SCHEMA_VERSION
    run_id: str
    message_id: str
    sender: str
    receiver: str
    sent_at: str
    kind: MessageKind
    payload: AnyPayload

    @model_validator(mode="after")
    def _kind_matches(self) -> "AgentMessage":
        if PAYLOAD_KINDS[type(self.payload)] != self.kind:
            raise ValueError(f"kind {self.kind!r} does not match payload {type(self.payload).__name__}")
        return self

    @property
    def status(self) -> str | None:
        return getattr(self.payload, "status", None)


def wrap(payload: BaseModel, *, run_id: str, sender: str, receiver: str, seq: int) -> AgentMessage:
    """Put a validated payload in an envelope."""
    kind = PAYLOAD_KINDS[type(payload)]
    return AgentMessage(
        run_id=run_id, message_id=f"{run_id}:{seq:02d}:{kind}", sender=sender,
        receiver=receiver, sent_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        kind=kind, payload=payload)


def output_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema for the SDK's ``output_format`` (draft-07 compatible:
    Pydantic emits ``$defs`` / ``$ref`` / ``anyOf`` / ``enum`` only)."""
    return model.model_json_schema()


# ---------------------------------------------------------------- result


class ValidationReport(_Strict):
    stage: str
    passed: bool
    #: 0 = the first hand-off of the stage; n = after the n-th revision.
    round: int = 0
    findings: list[Finding] = Field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "error"]


class ActionRecord(_Strict):
    po_id: str
    sku_id: str | None = None
    option: str
    supplier_id: str
    action_cost: float | None = None
    total_cost: float | None = None
    arrival_date: str | None = None
    status: Literal["recorded", "rejected"]
    #: The decision record written by the checkpoint. ``decided_by`` says what
    #: actually made it: ``human`` | ``scripted_policy`` | ``auto_approval_rule``
    #: | ``system_refusal``.
    approval: dict[str, Any] = Field(default_factory=dict)


class AgentUsage(_Strict):
    agent: str
    model: str | None = None
    sessions: int = 0
    num_turns: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cost_usd: float = 0.0
    wall_clock_s: float = 0.0
    api_duration_s: float = 0.0


class Reading(_Strict):
    """What a run concluded about one notice, in the scorer's terms."""

    entity_type: str | None = None
    entity_id: str | None = None
    #: ``{"kind", "value"}`` when the entity was derived from a reference.
    entity_reference: dict[str, Any] | None = None
    delay_days: int | None = None
    delay_basis: str | None = None
    affected_po_ids: list[str] | None = None
    at_risk_po_ids: list[str] | None = None
    recommendations: list[dict[str, Any]] = Field(default_factory=list)


class RunResult(Reading):
    """Final output of one scenario; the only thing the scorer reads.

    The inherited ``Reading`` fields are what the system **delivered**: they
    are filled only from hand-offs that passed validation (a rejected signal
    delivers no entity, a rejected plan no recommendation). ``claimed`` is
    what the agents **said** in their last hand-off of each stage, validated
    or not. The scorer reports both; delivered is the headline.
    """

    system: str
    split: str
    scenario_id: str
    event_id: str
    run_id: str
    outcome: Outcome
    #: What the agents proposed before the validator / routing had a say.
    proposed_outcome: Outcome | None = None
    escalation: dict[str, Any] | None = None
    claimed: Reading = Field(default_factory=Reading)
    actions: list[ActionRecord] = Field(default_factory=list)
    #: At-risk orders of a validated plan that ended with no recorded action.
    unresolved_po_ids: list[str] = Field(default_factory=list)
    #: ``revision_rounds`` per stage, ``challenges`` raised, ``challenge_resolution``.
    interactions: dict[str, Any] = Field(default_factory=dict)
    validation: list[ValidationReport] = Field(default_factory=list)
    usage: list[AgentUsage] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    wall_clock_s: float = 0.0
    #: Relative to the results directory (never an absolute path).
    trace_file: str | None = None
    error: str | None = None
