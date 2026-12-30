"""Unit tests: rate limiter, circuit breaker, canary router, mock backends."""
import time

import pytest

from app import backends
from app.breaker import BreakerState, CircuitBreaker
from app.config import Settings, _parse_float, _parse_int, _parse_keys, _parse_weights
from app.ratelimit import RateLimiter, TokenBucket
from app.router import pick_version


def test_bucket_allows_burst_then_blocks():
    bucket = TokenBucket(capacity=3, refill_per_sec=0)
    assert [bucket.try_consume()[0] for _ in range(3)] == [True, True, True]
    allowed, retry_after = bucket.try_consume()
    assert allowed is False
    assert retry_after > 0


def test_bucket_refills_over_time():
    bucket = TokenBucket(capacity=1, refill_per_sec=50)
    assert bucket.try_consume()[0] is True
    assert bucket.try_consume()[0] is False
    time.sleep(0.05)  # ~2.5 tokens at 50/s, capped at capacity 1
    assert bucket.try_consume()[0] is True


def test_limiter_is_per_key():
    limiter = RateLimiter(capacity=1, refill_per_sec=0)
    assert limiter.allow("alice")[0] is True
    assert limiter.allow("alice")[0] is False
    assert limiter.allow("bob")[0] is True  # separate bucket


def test_limiter_bucket_count_tracks_distinct_keys():
    limiter = RateLimiter(capacity=5, refill_per_sec=1)
    assert limiter.bucket_count() == 0
    limiter.allow("alice")
    limiter.allow("alice")  # same key reuses its bucket
    limiter.allow("bob")
    assert limiter.bucket_count() == 2


def test_breaker_opens_after_threshold():
    breaker = CircuitBreaker(failure_threshold=3, reset_seconds=60)
    assert breaker.allow() is True
    for _ in range(3):
        breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    assert breaker.allow() is False


def test_breaker_success_resets_failures():
    breaker = CircuitBreaker(failure_threshold=3, reset_seconds=60)
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state is BreakerState.CLOSED


def test_breaker_half_open_then_recovers():
    breaker = CircuitBreaker(failure_threshold=1, reset_seconds=0.05)
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    time.sleep(0.06)
    assert breaker.state is BreakerState.HALF_OPEN
    assert breaker.allow() is True
    breaker.record_success()
    assert breaker.state is BreakerState.CLOSED


def test_breaker_half_open_failure_reopens():
    breaker = CircuitBreaker(failure_threshold=1, reset_seconds=0.05)
    breaker.record_failure()
    time.sleep(0.06)
    assert breaker.state is BreakerState.HALF_OPEN
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN


def test_router_is_deterministic_per_request_id():
    weights = {"v1": 90, "v2": 10}
    assert pick_version("req-123", weights) == pick_version("req-123", weights)


def test_router_respects_weights_approximately():
    weights = {"v1": 90, "v2": 10}
    picks = [pick_version(f"req-{i}", weights) for i in range(2000)]
    v2_share = picks.count("v2") / len(picks)
    assert 0.05 < v2_share < 0.15  # ~10%, generous bounds for hashing


def test_router_single_version():
    assert pick_version("anything", {"v1": 100}) == "v1"


def test_router_rejects_empty_weights():
    with pytest.raises(ValueError):
        pick_version("x", {})


def test_parse_keys_trims_and_drops_blanks():
    assert _parse_keys(" key-a ,key-b,, key-c ") == {"key-a", "key-b", "key-c"}
    assert _parse_keys("") == frozenset()
    assert _parse_keys(" , ,") == frozenset()


def test_parse_weights_happy_path():
    default = {"v1": 90, "v2": 10}
    assert _parse_weights("v1=90,v2=10", default) == {"v1": 90, "v2": 10}
    assert _parse_weights(" v2 = 25 , v1 = 75 ", default) == {"v1": 75, "v2": 25}
    assert _parse_weights("", default) == default  # unset -> default


def test_parse_weights_junk_falls_back_to_default():
    default = {"v1": 90, "v2": 10}
    assert _parse_weights("nonsense", default) == default
    assert _parse_weights("v1=abc", default) == default
    assert _parse_weights("v1=-5,v2=10", default) == default  # negative weight
    assert _parse_weights("v1=0,v2=0", default) == default  # sums to zero


def test_parse_float_and_int_fallbacks(monkeypatch):
    monkeypatch.setenv("X_FLOAT", "2.5")
    assert _parse_float("X_FLOAT", 5.0, minimum=0.1) == 2.5
    monkeypatch.setenv("X_FLOAT", "abc")
    assert _parse_float("X_FLOAT", 5.0, minimum=0.1) == 5.0  # junk -> default
    monkeypatch.setenv("X_FLOAT", "-1")
    assert _parse_float("X_FLOAT", 5.0, minimum=0.1) == 5.0  # below minimum
    monkeypatch.setenv("X_FLOAT", "")
    assert _parse_float("X_FLOAT", 5.0, minimum=0.1) == 5.0  # unset/blank
    monkeypatch.setenv("X_INT", "7")
    assert _parse_int("X_INT", 3, minimum=1) == 7
    monkeypatch.setenv("X_INT", "3.5")
    assert _parse_int("X_INT", 3, minimum=1) == 3  # not an int -> default
    monkeypatch.setenv("X_INT", "0")
    assert _parse_int("X_INT", 3, minimum=1) == 3  # below minimum


def test_parse_float_rejects_non_finite(monkeypatch):
    # float("inf") passes a >= minimum check, then an infinite timeout
    # never fires and an infinite breaker reset never half-opens.
    monkeypatch.setenv("X_FLOAT", "inf")
    assert _parse_float("X_FLOAT", 5.0, minimum=0.1) == 5.0
    monkeypatch.setenv("X_FLOAT", "-inf")
    assert _parse_float("X_FLOAT", 5.0, minimum=0.1) == 5.0
    monkeypatch.setenv("X_FLOAT", "nan")
    assert _parse_float("X_FLOAT", 5.0, minimum=0.1) == 5.0


def test_parse_weights_rejects_empty_and_duplicate_names():
    default = {"v1": 90, "v2": 10}
    assert _parse_weights("=90,v2=10", default) == default  # empty version name
    assert _parse_weights("v1=90,v1=10", default) == default  # duplicate overwrote silently
    assert _parse_weights("v1=90, v1 =10", default) == default  # duplicate after trim


def test_settings_junk_numeric_env_falls_back(monkeypatch):
    # A typo'd ConfigMap value must not crash the gateway at import:
    # Settings() falls back to the safe defaults instead of raising.
    monkeypatch.setenv("RATE_LIMIT_CAPACITY", "abc")
    monkeypatch.setenv("BACKEND_TIMEOUT_SECONDS", "-2")
    monkeypatch.setenv("BREAKER_FAILURE_THRESHOLD", "soon")
    monkeypatch.setenv("BREAKER_RESET_SECONDS", "never")
    s = Settings()
    assert s.rate_limit_capacity == 20.0
    assert s.backend_timeout_seconds == 5.0
    assert s.breaker_failure_threshold == 3
    assert s.breaker_reset_seconds == 30.0


def test_settings_valid_numeric_env_is_used(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_CAPACITY", "50")
    monkeypatch.setenv("BREAKER_FAILURE_THRESHOLD", "5")
    s = Settings()
    assert s.rate_limit_capacity == 50.0
    assert s.breaker_failure_threshold == 5


def test_mock_classify_positive_negative_neutral():
    assert backends.mock_classify("I love this, it is great")[0] == "positive"
    assert backends.mock_classify("terrible, broken and useless")[0] == "negative"
    assert backends.mock_classify("the package arrived on tuesday")[0] == "neutral"


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _fake_client_class(payload):
    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return _FakeResponse(payload)

    return FakeClient


def test_http_classify_malformed_payload_is_backend_error(monkeypatch):
    import asyncio

    # A reply missing "label" used to escape as a bare KeyError, so the
    # gateway 500'd and the breaker never recorded the failure.
    monkeypatch.setattr(backends.httpx, "AsyncClient", _fake_client_class({"confidence": 0.9}))
    with pytest.raises(backends.BackendError):
        asyncio.run(backends.http_classify("http://backend", "great", 1.0))
    monkeypatch.setattr(
        backends.httpx, "AsyncClient",
        _fake_client_class({"label": "positive", "confidence": 7}),
    )
    with pytest.raises(backends.BackendError):
        asyncio.run(backends.http_classify("http://backend", "great", 1.0))


def test_http_classify_happy_payload(monkeypatch):
    import asyncio

    monkeypatch.setattr(
        backends.httpx, "AsyncClient",
        _fake_client_class({"label": "positive", "confidence": 0.8, "model_version": "v9"}),
    )
    assert asyncio.run(backends.http_classify("http://backend", "great", 1.0)) == (
        "positive", 0.8, "v9",
    )


def test_http_chat_malformed_payload_is_backend_error(monkeypatch):
    import asyncio

    # choices as an object (not a list) used to escape as KeyError(0)
    # from the extraction line outside the try block.
    monkeypatch.setattr(
        backends.httpx, "AsyncClient",
        _fake_client_class({"choices": {"message": {"content": "hi"}}}),
    )
    with pytest.raises(backends.BackendError):
        asyncio.run(backends.http_chat("http://backend", [{"role": "user", "content": "hi"}], "m", 1.0))
    monkeypatch.setattr(
        backends.httpx, "AsyncClient",
        _fake_client_class({"choices": [{"message": {"content": 42}}]}),
    )
    with pytest.raises(backends.BackendError):
        asyncio.run(backends.http_chat("http://backend", [{"role": "user", "content": "hi"}], "m", 1.0))


def test_http_chat_happy_payload(monkeypatch):
    import asyncio

    monkeypatch.setattr(
        backends.httpx, "AsyncClient",
        _fake_client_class({"choices": [{"message": {"content": "hello back"}}]}),
    )
    reply = asyncio.run(
        backends.http_chat("http://backend", [{"role": "user", "content": "hi"}], "m", 1.0)
    )
    assert reply == "hello back"


def test_mock_chat_echoes_last_user_message():
    reply = backends.mock_chat(
        [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
         {"role": "user", "content": "what is 2+2?"}]
    )
    assert "what is 2+2?" in reply


def test_breaker_half_open_admits_one_trial_only():
    breaker = CircuitBreaker(failure_threshold=1, reset_seconds=0.05)
    breaker.record_failure()
    time.sleep(0.06)
    assert breaker.allow() is True   # the trial
    assert breaker.allow() is False  # everyone else waits for its verdict
    assert breaker.snapshot()["trial_in_flight"] is True
    breaker.record_success()
    assert breaker.allow() is True   # closed again, normal traffic


def test_breaker_failed_trial_reopens_and_next_window_gets_a_trial():
    breaker = CircuitBreaker(failure_threshold=1, reset_seconds=0.05)
    breaker.record_failure()
    time.sleep(0.06)
    assert breaker.allow() is True
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    assert breaker.allow() is False
    time.sleep(0.06)
    assert breaker.allow() is True   # fresh trial, not stuck claimed


def test_backend_url_parsing(monkeypatch):
    from app.config import _parse_backend_url

    monkeypatch.setenv("X_BACKEND_URL", " http://classify:8000/ ")
    assert _parse_backend_url("X_BACKEND_URL") == "http://classify:8000"
    monkeypatch.setenv("X_BACKEND_URL", "")
    assert _parse_backend_url("X_BACKEND_URL") == ""  # empty = mock
    # Credentials would be echoed by /platform/status; a query string
    # breaks the /predict path join. Both fail at startup, and the
    # error must not echo the value back.
    for junk in (
        "https://user:hunter2@backend.example",
        "http://backend.example?token=abc",
        "http://backend.example#frag",
        "ftp://backend.example",
        "backend.example",
        "http://backend.example:99999",
        "http://back end.example",
    ):
        monkeypatch.setenv("X_BACKEND_URL", junk)
        with pytest.raises(ValueError) as excinfo:
            _parse_backend_url("X_BACKEND_URL")
        assert "hunter2" not in str(excinfo.value)


def test_settings_rejects_credentialed_backend_url(monkeypatch):
    monkeypatch.setenv("CLASSIFY_BACKEND_URL", "https://user:hunter2@backend.example")
    with pytest.raises(ValueError, match="CLASSIFY_BACKEND_URL"):
        Settings()


def test_backend_blank_payloads_are_backend_errors(monkeypatch):
    import asyncio

    # A whitespace label / empty chat reply used to pass as a healthy
    # 200, so the breaker never saw the backend failing.
    monkeypatch.setattr(
        backends.httpx, "AsyncClient",
        _fake_client_class({"label": "   ", "confidence": 0.9}),
    )
    with pytest.raises(backends.BackendError):
        asyncio.run(backends.http_classify("http://backend", "great", 1.0))
    monkeypatch.setattr(
        backends.httpx, "AsyncClient",
        _fake_client_class({"choices": [{"message": {"content": "  "}}]}),
    )
    with pytest.raises(backends.BackendError):
        asyncio.run(
            backends.http_chat(
                "http://backend", [{"role": "user", "content": "hi"}], "m", 1.0
            )
        )
    # A version with a newline would break the X-Model-Version
    # header; it degrades to "unknown" instead of failing the call.
    monkeypatch.setattr(
        backends.httpx, "AsyncClient",
        _fake_client_class(
            {"label": " positive ", "confidence": 0.8,
             "model_version": "v1\nInjected: x"}
        ),
    )
    assert asyncio.run(backends.http_classify("http://backend", "great", 1.0)) == (
        "positive", 0.8, "unknown",
    )
