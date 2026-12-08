"""Multi-agent supplier-disruption response on the Claude Agent SDK.

Three agents (Signal Monitor, Risk Assessor, Mitigation Planner), each its
own SDK session with its own prompt, tools and model; typed hand-offs; a
deterministic validator; a human checkpoint on the action-submitting tool;
a JSON-lines trace per run. See README.md.
"""
