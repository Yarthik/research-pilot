import pytest
from pydantic import BaseModel

from researchpilot import llm

from .conftest import FakeLLM


class AuthenticationError(Exception):
    pass


def test_structured_and_complete_use_the_configured_model(fake_llm):
    fake_llm.text = "hello"
    assert llm.complete("hi") == "hello"


def test_complete_joins_content_blocks(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(fake, "invoke", lambda _p: type("M", (), {"content": [{"text": "a"}, {"text": "b"}]})())
    assert llm.complete("hi", llm=fake) == "ab"


@pytest.mark.parametrize(
    "exc",
    [AuthenticationError("bad key"), RuntimeError("Invalid API key provided"), RuntimeError("model_not_found")],
)
def test_auth_errors_become_config_errors(exc):
    from pydantic import BaseModel

    class Dummy(BaseModel):
        x: int = 0

    fake = FakeLLM(responses={"Dummy": [exc]})
    with pytest.raises(llm.LLMConfigError):
        llm.structured(Dummy, fake).invoke("prompt")


def test_transient_errors_pass_through():
    from pydantic import BaseModel

    class Dummy(BaseModel):
        x: int = 0

    fake = FakeLLM(responses={"Dummy": [TimeoutError("read timed out")]})
    with pytest.raises(TimeoutError):
        llm.structured(Dummy, fake).invoke("prompt")


def test_make_llm_passes_max_tokens_only_when_given(monkeypatch):
    pytest.importorskip("langchain_groq")
    monkeypatch.setenv("GROQ_API_KEY", "dummy")  # no network call: the model is only constructed
    assert llm.make_llm("groq", "qwen/qwen3.8-27b", max_tokens=1000).max_tokens == 1000
    assert llm.make_llm("groq", "qwen/qwen3.8-27b").max_tokens is None


def test_unknown_provider_gives_a_helpful_error():
    pytest.importorskip("langchain")
    with pytest.raises(llm.LLMConfigError):
        llm.make_llm("not-a-provider", "model")


class _FakeGroq:
    """Records which structured-output method was requested; each method has a scripted outcome."""

    _llm_type = "groq-chat"

    def __init__(self, outcomes):
        self.outcomes, self.requested, self.called, self.prompts = outcomes, [], [], {}

    def with_structured_output(self, schema, method="function_calling", strict=None):
        from langchain_core.runnables import RunnableLambda

        self.requested.append((method, strict))

        def run(prompt):
            self.called.append(method)
            self.prompts[method] = prompt
            outcome = self.outcomes[method]
            if isinstance(outcome, Exception):
                raise outcome
            return schema(**outcome)

        return RunnableLambda(run)


def _groq_error(cls, status):
    import httpx

    response = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat"))
    return cls(f"Error code: {status}", response=response, body=None)


class _Plan(BaseModel):
    queries: list[str]


def test_groq_uses_native_json_schema_mode():
    fake = _FakeGroq({"json_schema": {"queries": ["a"]}, "function_calling": {"queries": ["tool"]}})
    assert llm.structured(_Plan, fake).invoke("p").queries == ["a"]
    assert ("json_schema", True) in fake.requested and fake.called == ["json_schema"]


def test_groq_json_schema_rejection_falls_back_to_tool_calling(caplog):
    groq = pytest.importorskip("groq")
    fake = _FakeGroq({"json_schema": _groq_error(groq.BadRequestError, 400), "function_calling": {"queries": ["t"]}})
    assert llm.structured(_Plan, fake).invoke("p").queries == ["t"]
    assert fake.called == ["json_schema", "function_calling"]
    assert "using tool calling" in caplog.text


def test_groq_tool_calling_rejection_falls_back_to_json_mode_with_the_schema(caplog):
    groq = pytest.importorskip("groq")
    fake = _FakeGroq(
        {
            "json_schema": _groq_error(groq.BadRequestError, 400),
            "function_calling": _groq_error(groq.BadRequestError, 400),
            "json_mode": {"queries": ["j"]},
        }
    )
    assert llm.structured(_Plan, fake).invoke("p").queries == ["j"]
    assert fake.called == ["json_schema", "function_calling", "json_mode"]
    sent = fake.prompts["json_mode"]
    assert sent.startswith("p\n\n") and "JSON schema" in sent and '"queries"' in sent
    assert "using JSON mode" in caplog.text


def test_groq_json_mode_fallback_appends_to_a_message_list():
    groq = pytest.importorskip("groq")
    error = _groq_error(groq.BadRequestError, 400)
    fake = _FakeGroq({"json_schema": error, "function_calling": error, "json_mode": {"queries": ["j"]}})
    llm.structured(_Plan, fake).invoke([("human", "p")])
    sent = fake.prompts["json_mode"]
    assert sent[0] == ("human", "p") and sent[-1][0] == "human" and '"queries"' in sent[-1][1]


def test_groq_rate_limit_is_not_swallowed_by_the_fallback():
    groq = pytest.importorskip("groq")
    fake = _FakeGroq({"json_schema": _groq_error(groq.RateLimitError, 429), "function_calling": {"queries": ["t"]}})
    with pytest.raises(llm.LLMRateLimitError) as caught:
        llm.structured(_Plan, fake).invoke("p")
    assert isinstance(caught.value.__cause__, groq.RateLimitError)  # the original error stays chained
    assert fake.called == ["json_schema"]  # no second attempt through tool calling


def test_other_providers_keep_tool_calling(fake_llm):
    fake_llm.responses = {"_Plan": [{"queries": ["x"]}]}
    assert llm.structured(_Plan, fake_llm).invoke("p").queries == ["x"]


def _rate_limit_error(message: str, status: int = 429):
    groq = pytest.importorskip("groq")
    return groq.RateLimitError(f"Error code: {status} - {message}", response=_groq_response(status), body=None)


def _groq_response(status):
    import httpx

    return httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat"))


DAILY = "Rate limit reached for model `openai/gpt-oss-120b` in organization `org_secret` on tokens per day (TPD)"
PER_MINUTE = (
    "Rate limit reached for model `openai/gpt-oss-120b` in organization `org_secret` on tokens per minute (TPM)"
)


OUTPUT_PER_MINUTE = (
    "Request too large for model `qwen/qwen3.8-27b` in organization `org_secret` service tier `on_demand` on "
    "output tokens per minute (OTPM): Limit 1000, Requested 1421. Need more tokens? Upgrade to Dev Tier today "
    "at https://console.groq.com/settings/billing"
)


@pytest.mark.parametrize(
    "message, daily, too_large",
    [(DAILY, True, False), (PER_MINUTE, False, False), (OUTPUT_PER_MINUTE, False, True)],
)
def test_rate_limits_become_a_friendly_error_without_the_providers_text(message, daily, too_large):
    fake = FakeLLM(responses={"_Plan": [_rate_limit_error(message)]})
    with pytest.raises(llm.LLMRateLimitError) as caught:
        llm.structured(_Plan, fake).invoke("p")
    error = caught.value
    assert error.daily is daily
    assert error.too_large is too_large
    assert "org_secret" not in str(error) and "429" not in str(error)  # nothing from the provider leaks
    assert "org_secret" in error.detail  # ...but it is kept for the logs


def test_complete_also_raises_the_rate_limit_error():
    class Limited(FakeLLM):
        def invoke(self, prompt):
            raise _rate_limit_error(DAILY)

    with pytest.raises(llm.LLMRateLimitError):
        llm.complete("hi", llm=Limited())


@pytest.mark.parametrize(
    "exc, expected",
    [
        (RuntimeError("Error code: 429 - {'code': 'rate_limit_exceeded'}"), True),
        (RuntimeError("429 RESOURCE_EXHAUSTED. Quota exceeded"), True),
        (type("RateLimitError", (Exception,), {})("slow down"), True),  # OpenAI / Anthropic class name
        (TimeoutError("read timed out"), False),
        (ValueError("could not parse structured output"), False),
    ],
)
def test_is_rate_limit_error(exc, expected):
    assert llm.is_rate_limit_error(exc) is expected


REQUEST_TOO_LARGE = (
    "{'error': {'message': 'Request too large for model `openai/gpt-oss-120b` in organization `org_secret` service "
    "tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 9214, please reduce your message size and "
    "try again. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', "
    "'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
)


def test_groqs_request_too_large_gets_its_own_flag_not_the_per_minute_one():
    groq = pytest.importorskip("groq")
    # Groq answers HTTP 413, which its SDK raises as a plain APIStatusError, not a RateLimitError.
    error = groq.APIStatusError(f"Error code: 413 - {REQUEST_TOO_LARGE}", response=_groq_response(413), body=None)
    assert llm.is_request_too_large(error) and llm.is_rate_limit_error(error)
    fake = FakeLLM(responses={"_Plan": [error]})
    with pytest.raises(llm.LLMRateLimitError) as caught:
        llm.structured(_Plan, fake).invoke("p")
    assert caught.value.too_large is True and caught.value.daily is False  # "per minute" and "billing" lose
    assert "org_secret" not in str(caught.value) and "org_secret" in caught.value.detail


@pytest.mark.parametrize(
    "exc, expected",
    [
        (RuntimeError(f"Error code: 413 - {REQUEST_TOO_LARGE}"), True),
        (RuntimeError(f"Error code: 429 - {PER_MINUTE}"), False),
        (RuntimeError(f"Error code: 429 - {DAILY}"), False),
        (ValueError("could not parse structured output"), False),
    ],
)
def test_is_request_too_large(exc, expected):
    assert llm.is_request_too_large(exc) is expected
    if expected:
        assert llm._rate_limit_error(exc).too_large and not llm._rate_limit_error(exc).daily
