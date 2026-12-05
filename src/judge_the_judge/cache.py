"""
Response cache: never pay twice for the same model call.

A call is identified by its cache key: provider, model, settings, the
exact messages, and a ``sample`` number. ``sample`` lets an experiment
ask the same question again on purpose (sample=1, 2, ...) and get a fresh
answer instead of the cached one.
"""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from judge_the_judge.paths import CACHE_PATH
from judge_the_judge.schemas import LLMResult


def make_cache_key(
    provider: str,
    model_id: str,
    request_params: dict[str, Any],
    messages: list[dict[str, str]],
    sample: int,
) -> str:
    """A fingerprint of everything that can change a model's answer."""

    payload = {
        "provider": provider,
        "model_id": model_id,
        "request_params": request_params,
        "messages": messages,
        "sample": sample,
    }
    # sort_keys: the same settings in a different order give the same key
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """One SQLite table: cache key -> stored LLMResult (as JSON)."""

    def __init__(self, path: str | Path = CACHE_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._execute(
            "CREATE TABLE IF NOT EXISTS responses "
            "(key TEXT PRIMARY KEY, result TEXT NOT NULL)"
        )

    def get(self, key: str) -> LLMResult | None:
        row = self._execute("SELECT result FROM responses WHERE key = ?", (key,))
        if row is None:
            return None

        result = LLMResult.model_validate_json(row[0])
        return result.model_copy(update={"cache_hit": True})

    def put(self, result: LLMResult) -> None:
        self._execute(
            "INSERT OR REPLACE INTO responses (key, result) VALUES (?, ?)",
            (result.cache_key, result.model_dump_json()),
        )

    def _execute(self, sql: str, params: tuple = ()):
        # A fresh connection per call, always closed afterwards: Windows
        # locks open files. "with conn" commits; closing() closes.
        with closing(sqlite3.connect(self.path)) as conn, conn:
            return conn.execute(sql, params).fetchone()
