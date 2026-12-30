"""Model backends behind the gateway.

Default is a deterministic in-process mock per capability (a lexicon
scorer, an echo chat) so the gateway runs anywhere. With
CLASSIFY_BACKEND_URL / CHAT_BACKEND_URL set, calls proxy to the real
services instead. httpx runs with trust_env=False so proxy env vars on
the host can't hijack cluster-internal calls.
"""
from __future__ import annotations

import httpx

MOCK_CLASSIFIER_VERSION = "mock-lexicon-v1"
MOCK_CHAT_VERSION = "mock-echo-v1"

_POSITIVE = {
    "love", "great", "excellent", "fantastic", "wonderful", "best",
    "happy", "perfect", "amazing", "good", "awesome", "brilliant",
}
_NEGATIVE = {
    "hate", "terrible", "awful", "worst", "bad", "broken", "useless",
    "disappointed", "poor", "horrible", "slow", "buggy",
}


class BackendError(Exception):
    pass


def mock_classify(text: str) -> tuple[str, float]:
    words = {w.strip(".,!?;:\"'()").lower() for w in text.split()}
    pos = len(words & _POSITIVE)
    neg = len(words & _NEGATIVE)
    if pos == neg:
        return "neutral", 0.5
    label = "positive" if pos > neg else "negative"
    confidence = round(0.55 + 0.1 * abs(pos - neg), 4)
    return label, min(confidence, 0.99)


def mock_chat(messages: list[dict]) -> str:
    last_user = next(
        (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
        "",
    )
    return f"[mock] You said: {last_user[:200]}"


def _parse_classify_payload(data: object) -> tuple[str, float, str]:
    """Pull (label, confidence, version) out of a /predict reply.

    Anything that doesn't match the expected shape is a backend
    failure, not a gateway crash: raising BackendError here is what
    makes the caller record a breaker failure and serve the fallback
    instead of returning a 500 for someone else's bad JSON.
    """
    if not isinstance(data, dict):
        raise BackendError(f"classify backend returned non-object JSON: {type(data).__name__}")
    label = data.get("label")
    confidence = data.get("confidence")
    if not isinstance(label, str) or not label.strip():
        raise BackendError("classify backend reply has no usable label")
    label = label.strip()
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise BackendError("classify backend reply has no numeric confidence")
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        raise BackendError(f"classify backend confidence out of range: {confidence}")
    version = data.get("model_version", "unknown")
    # The version lands in the X-Model-Version header, so a blank or
    # control-character value from a backend would either read as
    # "+canary-v1" or break header encoding outright. It's optional
    # metadata — degrade it to "unknown" rather than fail the call.
    if (
        not isinstance(version, str)
        or not version.strip()
        or len(version.strip()) > 128
        or any(ord(c) < 32 or ord(c) == 127 for c in version)
    ):
        version = "unknown"
    else:
        version = version.strip()
    return label, confidence, version


def _parse_chat_payload(data: object) -> str:
    if not isinstance(data, dict):
        raise BackendError(f"chat backend returned non-object JSON: {type(data).__name__}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise BackendError("chat backend reply has no choices")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    # An empty reply is a failed generation wearing a 200. Treat it
    # as a backend failure so the breaker and fallback engage.
    if not isinstance(content, str) or not content.strip():
        raise BackendError("chat backend reply has no message content")
    return content


async def http_classify(url: str, text: str, timeout: float) -> tuple[str, float, str]:
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=timeout) as client:
            resp = await client.post(f"{url}/predict", json={"text": text})
            resp.raise_for_status()
            data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise BackendError(f"classify backend failed: {exc}") from exc
    return _parse_classify_payload(data)


async def http_chat(url: str, messages: list[dict], model: str, timeout: float) -> str:
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=timeout) as client:
            resp = await client.post(
                f"{url}/v1/chat/completions",
                json={"model": model, "messages": messages},
            )
            resp.raise_for_status()
            data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise BackendError(f"chat backend failed: {exc}") from exc
    return _parse_chat_payload(data)
