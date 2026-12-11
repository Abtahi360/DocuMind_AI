"""LLM provider adapter.

The reasoning engine only depends on ``LLMProvider.decide(system, user)``, which
returns a validated ``LLMDecision``. ``GeminiProvider`` implements it with the
``google-genai`` SDK (structured JSON output, temperature 0). ``StaticProvider``
is used by tests.

Failure policy: at most one retry, and only for transient errors (HTTP 5xx,
timeouts), malformed output, or a 429 whose requested retry delay is short. A 429
raises ``RateLimitError`` (with the quota IDs and retry delay Gemini reports); a
per-day quota is never retried. Anything else raises ``LLMError``. The API answers
HTTP 503 in both cases: an LLM failure is never disguised as an abstention.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable, Protocol

from pydantic import ValidationError

from .schemas import LLMDecision, decision_from_dict

log = logging.getLogger("documind.llm")

# Longest provider-requested wait the API will spend inside one request before retrying.
RETRY_WAIT_LIMIT_S = 10.0


class LLMError(RuntimeError):
    """The LLM could not produce a valid decision."""


class RateLimitError(LLMError):
    """The provider refused the call because a usage quota is exhausted (HTTP 429)."""

    def __init__(self, message: str, retry_after_s: float | None = None, quota_ids: list[str] | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s
        self.quota_ids = list(quota_ids or [])

    @property
    def daily(self) -> bool:
        """True when a per-day quota is exhausted: retrying within minutes cannot help."""
        return any("perday" in q.lower() for q in self.quota_ids)


_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")
_RETRY_IN = re.compile(r"retry in (\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_QUOTA_ID = re.compile(r"quotaId['\"]?\s*[:=]\s*['\"]([A-Za-z0-9_\-]+)")


def quota_info(exc: Exception) -> tuple[float | None, list[str]]:
    """Retry delay (seconds) and quota IDs from a Gemini 429 error.

    Gemini reports them as ``google.rpc.RetryInfo.retryDelay`` ("33s") and
    ``google.rpc.QuotaFailure.violations[].quotaId`` inside the error details.
    The structured details are read when present; the message text is the fallback.
    """
    blobs = [str(exc)]
    details = getattr(exc, "details", None)
    if details is not None:
        try:
            blobs.append(json.dumps(details))
        except (TypeError, ValueError):
            blobs.append(str(details))
    text = "\n".join(blobs)
    delay = None
    for pattern in (_RETRY_DELAY, _RETRY_IN):
        match = pattern.search(text)
        if match:
            delay = float(match.group(1))
            break
    quota_ids = sorted(set(_QUOTA_ID.findall(text)))
    return delay, quota_ids


class LLMProvider(Protocol):
    name: str
    model: str

    def decide(self, system: str, user: str) -> LLMDecision: ...


def parse_decision(raw_text: str) -> LLMDecision:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output is not JSON: {exc}") from exc
    return decision_from_dict(data)


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout_s: float = 60.0, max_retries: int = 1):
        from google import genai
        from google.genai import types

        self._genai = genai
        self._types = types
        self.model = model
        self.max_retries = max(0, int(max_retries))
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.use_schema = True
        self.last_usage: dict | None = None

    def _config(self, system: str):
        kwargs = dict(system_instruction=system, temperature=0.0, response_mime_type="application/json")
        if self.use_schema:
            kwargs["response_schema"] = LLMDecision
        return self._types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _status_code(exc: Exception) -> int | None:
        for attr in ("code", "status_code"):
            value = getattr(exc, attr, None)
            if isinstance(value, int):
                return value
        return None

    def decide(self, system: str, user: str) -> LLMDecision:
        from google.genai import errors as genai_errors

        attempts = self.max_retries + 1
        last_error: Exception | None = None
        schema_fallback_used = False
        attempt = 0
        while attempt < attempts:
            attempt += 1
            try:
                response = self.client.models.generate_content(model=self.model, contents=user, config=self._config(system))
                usage = getattr(response, "usage_metadata", None)
                if usage is not None:
                    self.last_usage = {
                        "prompt_tokens": getattr(usage, "prompt_token_count", None),
                        "output_tokens": getattr(usage, "candidates_token_count", None),
                    }
                return parse_decision(response.text)
            except genai_errors.APIError as exc:
                code = self._status_code(exc)
                last_error = exc
                message = str(exc)
                if code == 400 and self.use_schema and not schema_fallback_used and "schema" in message.lower():
                    # Structured-output schema rejected: retry once with JSON mode + prompt-described schema.
                    log.warning("Gemini rejected response_schema (%s); retrying in plain JSON mode", message[:200])
                    self.use_schema = False
                    schema_fallback_used = True
                    attempt -= 1
                    continue
                if code == 429:
                    delay, quota_ids = quota_info(exc)
                    error = RateLimitError(
                        f"Gemini quota exhausted (429): quota={quota_ids or 'unknown'} retry_after={delay}",
                        retry_after_s=delay,
                        quota_ids=quota_ids,
                    )
                    log.warning("Gemini 429 on attempt %d: quota=%s retry_after=%s", attempt, quota_ids, delay)
                    # One retry, and only if the provider says a short wait will help.
                    if not error.daily and attempt < attempts and (delay is None or delay <= RETRY_WAIT_LIMIT_S):
                        time.sleep(delay if delay is not None else 2.0)
                        continue
                    raise error from exc
                if code is not None and code >= 500 and attempt < attempts:
                    time.sleep(2.0 * attempt)
                    continue
                raise LLMError(f"Gemini API error {code}: {message[:300]}") from exc
            except (ValueError, ValidationError) as exc:  # malformed output
                last_error = exc
                if attempt < attempts:
                    continue
                raise LLMError(f"Gemini returned malformed output: {exc}") from exc
            except Exception as exc:  # noqa: BLE001 - network/timeouts from httpx etc.
                last_error = exc
                if attempt < attempts:
                    time.sleep(2.0 * attempt)
                    continue
                raise LLMError(f"Gemini request failed: {type(exc).__name__}: {exc}") from exc
        raise LLMError(f"Gemini request failed: {last_error}")


class StaticProvider:
    """Test double: returns decisions from a callable or a fixed queue."""

    name = "static"
    model = "static-test-double"

    def __init__(self, responder: Callable[[str, str], dict | LLMDecision | Exception] | list):
        self.responder = responder
        self.calls: list[tuple[str, str]] = []

    def decide(self, system: str, user: str) -> LLMDecision:
        self.calls.append((system, user))
        if callable(self.responder):
            result = self.responder(system, user)
        else:
            result = self.responder.pop(0)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, LLMDecision):
            return result
        return decision_from_dict(result)


def make_provider(settings) -> LLMProvider | None:
    """Build the configured provider, or None when no API key is configured."""
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            return None
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            timeout_s=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider!r}")
