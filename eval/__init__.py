"""Evaluation harness: scorer, oracle baseline, fault injection.

Only this package reads ``eval/keys/``. Nothing under ``src/scm_agents``
imports it, and no agent has a tool that could open a file.
"""
