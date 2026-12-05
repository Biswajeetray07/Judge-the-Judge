"""
Judge the Judge: measure how far an LLM judge can be trusted.

Every model call goes through ``judge_the_judge.llm.Gateway``, which wraps
Switchboard and guarantees: the configured model answered (no fallback),
identical calls are served from a cache, and deliberate repeats are fresh.
"""
