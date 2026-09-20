"""Unit tests for elkins_llm_promptcache.core.

All tests use fake/mocked clients — no live API calls, no credentials needed.
Run with:  uv run pytest   (or: pytest)
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from elkins_llm_promptcache import (
    CacheUsage,
    Preflight,
    cached_anthropic_call,
    cached_anthropic_call_with_tools,
    cached_bedrock_call,
    count_tokens_anthropic,
    count_tokens_bedrock,
    diagnose_anthropic_cache,
    preflight_cache,
)
from elkins_llm_promptcache import core
from elkins_llm_promptcache.core import cached_bedrock_call_with_tools


def _anthropic_usage(**overrides: Any) -> SimpleNamespace:
    """A minimal anthropic-shaped usage object for the fakes below."""
    fields = {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 512,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


# --------------------------------------------------------------------------- #
# CacheUsage
# --------------------------------------------------------------------------- #

def test_cache_usage_hit_flag_true_when_read_nonzero():
    u = CacheUsage(100, 20, 0, 512, "anthropic", raw=None)
    assert u.cache_hit is True


def test_cache_usage_hit_flag_false_when_read_zero():
    u = CacheUsage(100, 20, 512, 0, "anthropic", raw=None)
    assert u.cache_hit is False


def test_cache_usage_summary_states():
    assert "HIT" in CacheUsage(1, 1, 0, 9, "bedrock", raw=None).summary()
    assert "WRITE" in CacheUsage(1, 1, 9, 0, "bedrock", raw=None).summary()
    assert "no-cache" in CacheUsage(1, 1, 0, 0, "bedrock", raw=None).summary()


def test_stop_reason_defaults_to_none_so_positional_construction_still_works():
    """The field is appended and defaulted: six-argument callers are untouched.

    None means the provider did not report a reason, which is NOT the same as
    stopping cleanly -- so `truncated` must be False here rather than True.
    """
    u = CacheUsage(100, 20, 0, 512, "anthropic", raw=None)
    assert u.stop_reason is None
    assert u.truncated is False


@pytest.mark.parametrize(
    "reason, truncated",
    [
        ("max_tokens", True),
        ("end_turn", False),
        ("tool_use", False),
        ("stop_sequence", False),
        # Bedrock-only reasons. `truncated` must not read as "anything that is
        # not end_turn": a guardrail stop is a different problem with a
        # different fix, and calling it truncation sends you to raise a budget.
        ("guardrail_intervened", False),
        ("content_filtered", False),
        # First-party-only ones, same argument.
        ("refusal", False),
        ("pause_turn", False),
    ],
)
def test_truncated_is_true_for_max_tokens_alone(reason, truncated):
    u = CacheUsage(1, 1, 0, 0, "anthropic", raw=None, stop_reason=reason)
    assert u.truncated is truncated


def test_summary_calls_out_truncation_and_stays_quiet_on_a_clean_stop():
    truncated = CacheUsage(1, 1, 0, 9, "bedrock", raw=None, stop_reason="max_tokens")
    clean = CacheUsage(1, 1, 0, 9, "bedrock", raw=None, stop_reason="end_turn")
    assert "TRUNCATED" in truncated.summary()
    assert "TRUNCATED" not in clean.summary()
    # The cache state is still reported either way -- the suffix is additive.
    assert "HIT" in truncated.summary() and "HIT" in clean.summary()


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #

class FakeAnthropicClient:
    """Mimics anthropic.Anthropic just enough for cached_anthropic_call.

    Every content block carries ``.type``, as real SDK blocks do, and a
    ThinkingBlock precedes the text block by default. That ordering is the real
    default on Opus 5, where thinking is on unless disabled -- a fake whose
    content is a bare one-element list lets ``content[0].text`` pass in tests
    and fail on the first live call.

    Every response also carries ``stop_reason``, as every real one does. Pass
    ``text=None`` for the case that reason exists to catch: a budget spent
    entirely on thinking, which returns thinking blocks and no text block at all.
    """

    def __init__(
        self,
        usage: Any,
        text: str | None = "ok",
        *,
        thinking: bool = True,
        stop_reason: str = "end_turn",
    ):
        self._usage = usage
        self._text = text
        self._thinking = thinking
        self._stop_reason = stop_reason
        self.captured_kwargs: dict[str, Any] = {}
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any):
        self.captured_kwargs = kwargs
        blocks = []
        if self._thinking:
            blocks.append(SimpleNamespace(type="thinking", thinking="...reasoning..."))
        if self._text is not None:
            blocks.append(SimpleNamespace(type="text", text=self._text))
        return SimpleNamespace(
            usage=self._usage, content=blocks, stop_reason=self._stop_reason
        )


class FakeBedrockClient:
    """Mimics a boto3 bedrock-runtime client for the converse() call."""

    def __init__(self, response: dict[str, Any]):
        self._response = response
        self.captured_kwargs: dict[str, Any] = {}

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.captured_kwargs = kwargs
        return self._response


# --------------------------------------------------------------------------- #
# cached_anthropic_call
# --------------------------------------------------------------------------- #

def test_anthropic_call_normalizes_usage_and_sets_breakpoint():
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=512,
        cache_read_input_tokens=0,
    )
    client = FakeAnthropicClient(usage, text="analysis")

    text, norm = cached_anthropic_call(
        system_prompt="STABLE",
        user_message="question",
        client=client,
    )

    assert text == "analysis"
    assert norm.provider == "anthropic"
    assert norm.cache_write_tokens == 512
    assert norm.cache_read_tokens == 0
    assert norm.cache_hit is False

    # The system prompt must be sent as a cached text block.
    sys_block = client.captured_kwargs["system"][0]
    assert sys_block["cache_control"] == {"type": "ephemeral"}
    assert sys_block["text"] == "STABLE"


def test_anthropic_call_hit_on_second_shape():
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=512,
    )
    _, norm = cached_anthropic_call(
        system_prompt="STABLE",
        user_message="q",
        client=FakeAnthropicClient(usage),
    )
    assert norm.cache_hit is True
    assert norm.cache_read_tokens == 512


def test_anthropic_call_skips_thinking_block_when_extracting_text():
    """Regression: content[0] is a ThinkingBlock on Opus 5, and has no .text."""
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=512,
    )
    text, _ = cached_anthropic_call(
        system_prompt="STABLE",
        user_message="q",
        client=FakeAnthropicClient(usage, text="the answer", thinking=True),
    )
    assert text == "the answer"


def test_anthropic_call_returns_empty_string_when_no_text_block():
    """A thinking-only response (e.g. max_tokens hit mid-thought) must not raise."""
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
    )
    client = FakeAnthropicClient(usage, thinking=True)
    client._create = lambda **kw: SimpleNamespace(  # type: ignore[method-assign]
        usage=usage,
        content=[SimpleNamespace(type="thinking", thinking="...")],
    )
    client.messages = SimpleNamespace(create=client._create)
    text, _ = cached_anthropic_call(
        system_prompt="STABLE", user_message="q", client=client
    )
    assert text == ""


# --------------------------------------------------------------------------- #
# cached_bedrock_call
# --------------------------------------------------------------------------- #

def _bedrock_response(
    text: str = "answer", *, stop_reason: str = "end_turn", **usage: Any
) -> dict[str, Any]:
    """A Converse response. ``stopReason`` sits beside ``usage``, not inside it."""
    base = {
        "inputTokens": 10,
        "outputTokens": 5,
        "cacheWriteInputTokens": 0,
        "cacheReadInputTokens": 0,
    }
    base.update(usage)
    return {
        "output": {"message": {"content": [{"text": text}]}},
        "stopReason": stop_reason,
        "usage": base,
    }


def test_bedrock_call_inserts_cachepoint_after_system():
    client = FakeBedrockClient(_bedrock_response(cacheWriteInputTokens=1024))
    text, norm = cached_bedrock_call(
        system_prompt="STABLE",
        user_message="q",
        client=client,
    )
    assert text == "answer"
    assert norm.provider == "bedrock"
    assert norm.cache_write_tokens == 1024

    system = client.captured_kwargs["system"]
    assert system[0] == {"text": "STABLE"}
    assert system[1] == {"cachePoint": {"type": "default"}}


def test_bedrock_call_ttl_added_when_given():
    client = FakeBedrockClient(_bedrock_response())
    cached_bedrock_call(
        system_prompt="STABLE",
        user_message="q",
        ttl="1h",
        client=client,
    )
    assert client.captured_kwargs["system"][1] == {"cachePoint": {"type": "default", "ttl": "1h"}}


# --------------------------------------------------------------------------- #
# cached_bedrock_call_with_tools
# --------------------------------------------------------------------------- #

def _tool(name: str) -> dict[str, Any]:
    return {
        "toolSpec": {
            "name": name,
            "description": f"{name} tool",
            "inputSchema": {"json": {"type": "object", "properties": {}}},
        }
    }


def test_bedrock_tools_appends_cachepoint_and_does_not_mutate_input():
    tools = [_tool("search"), _tool("calc")]
    client = FakeBedrockClient(_bedrock_response(cacheWriteInputTokens=2048))

    response, norm = cached_bedrock_call_with_tools(
        system_prompt="STABLE",
        user_message="q",
        tools=tools,
        client=client,
    )

    # Full response returned (not just text) for tool-use inspection.
    assert response["usage"]["cacheWriteInputTokens"] == 2048
    assert norm.cache_write_tokens == 2048

    sent_tools = client.captured_kwargs["toolConfig"]["tools"]
    assert sent_tools[-1] == {"cachePoint": {"type": "default"}}
    assert len(sent_tools) == 3  # 2 tools + 1 cachePoint

    # Caller's original list must be untouched (no injected cachePoint).
    assert len(tools) == 2
    assert all("cachePoint" not in t for t in tools)


def test_bedrock_tools_system_breakpoint_toggle():
    tools = [_tool("search")]
    client = FakeBedrockClient(_bedrock_response())

    cached_bedrock_call_with_tools(
        system_prompt="STABLE",
        user_message="q",
        tools=tools,
        cache_system=False,
        client=client,
    )
    # With cache_system=False there should be no cachePoint in system.
    system = client.captured_kwargs["system"]
    assert system == [{"text": "STABLE"}]


def test_bedrock_tools_ttl_applies_to_both_breakpoints():
    tools = [_tool("search")]
    client = FakeBedrockClient(_bedrock_response())

    cached_bedrock_call_with_tools(
        system_prompt="STABLE",
        user_message="q",
        tools=tools,
        ttl="1h",
        client=client,
    )
    sent = client.captured_kwargs
    assert sent["toolConfig"]["tools"][-1] == {"cachePoint": {"type": "default", "ttl": "1h"}}
    assert sent["system"][-1] == {"cachePoint": {"type": "default", "ttl": "1h"}}


# --------------------------------------------------------------------------- #
# ttl and effort on the Anthropic path
# --------------------------------------------------------------------------- #

def test_anthropic_ttl_lands_in_cache_control():
    client = FakeAnthropicClient(_anthropic_usage())
    cached_anthropic_call(system_prompt="STABLE", user_message="q", ttl="1h", client=client)
    system = client.captured_kwargs["system"]
    assert system[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_anthropic_omitting_ttl_sends_no_ttl_key():
    client = FakeAnthropicClient(_anthropic_usage())
    cached_anthropic_call(system_prompt="STABLE", user_message="q", client=client)
    assert client.captured_kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_effort_nests_inside_output_config():
    client = FakeAnthropicClient(_anthropic_usage())
    cached_anthropic_call(system_prompt="STABLE", user_message="q", effort="low", client=client)
    # Inside output_config, never top-level: a top-level effort is silently ignored.
    assert client.captured_kwargs["output_config"] == {"effort": "low"}
    assert "effort" not in client.captured_kwargs


def test_anthropic_omitting_effort_sends_no_output_config():
    client = FakeAnthropicClient(_anthropic_usage())
    cached_anthropic_call(system_prompt="STABLE", user_message="q", client=client)
    assert "output_config" not in client.captured_kwargs


# --------------------------------------------------------------------------- #
# CACHE_MINIMUMS: the table has to match real ids, not tidy ones
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "model,expected",
    [
        ("claude-opus-5", 512),
        ("us.anthropic.claude-opus-5", 512),
        ("claude-fable-5-1", 512),
        ("claude-opus-4-8", 1024),
        ("us.anthropic.claude-sonnet-5", 1024),
        ("global.anthropic.claude-sonnet-4-5-20250929-v1:0", 1024),
        ("claude-opus-4-7", 2048),
        # Not monotonic, and the two that bite: Opus 4.6 needs 8x what Opus 5 needs,
        # and Haiku 4.5 needs more than Haiku 3.5.
        ("claude-opus-4-6", 4096),
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", 4096),
    ],
)
def test_cache_minimum_resolves_real_model_ids(model, expected):
    from elkins_llm_promptcache.core import _cache_minimum

    assert _cache_minimum(model) == expected


def test_cache_minimum_is_none_for_unlisted_model():
    """None must mean "unverified", and must not be confused with "no minimum"."""
    from elkins_llm_promptcache.core import _cache_minimum

    assert _cache_minimum("anthropic.claude-3-5-sonnet-20241022-v2:0") is None


# --------------------------------------------------------------------------- #
# Preflight
# --------------------------------------------------------------------------- #

def test_preflight_will_cache_is_tristate():
    over = Preflight(model="m", prefix_tokens=2000, minimum=1024, provider="anthropic")
    under = Preflight(model="m", prefix_tokens=200, minimum=1024, provider="anthropic")
    unknown = Preflight(model="m", prefix_tokens=2000, minimum=None, provider="anthropic")
    assert over.will_cache is True
    assert under.will_cache is False
    # Explicitly `is None`, not falsy: an unknown model must not read as "will not cache".
    assert unknown.will_cache is None


def test_preflight_boundary_is_inclusive():
    exactly = Preflight(model="m", prefix_tokens=1024, minimum=1024, provider="bedrock")
    assert exactly.will_cache is True


def test_preflight_reproduces_the_haiku_silent_no_op():
    """The llm-eval-validity finding, as a check: a 1219-token rubric caches on
    Sonnet 5 and silently does not on Haiku 4.5."""
    sonnet = Preflight(
        model="us.anthropic.claude-sonnet-5",
        prefix_tokens=1219,
        minimum=1024,
        provider="bedrock",
    )
    haiku = Preflight(
        model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        prefix_tokens=1219,
        minimum=4096,
        provider="bedrock",
    )
    assert sonnet.will_cache is True
    assert haiku.will_cache is False
    assert "SILENTLY" in haiku.summary()


def test_preflight_rejects_unknown_provider():
    with pytest.raises(ValueError, match="anthropic"):
        preflight_cache(system_prompt="x", provider="vertex")


# --------------------------------------------------------------------------- #
# Token counting
# --------------------------------------------------------------------------- #

class FakeCountingAnthropicClient:
    """Mimics anthropic.Anthropic.messages.count_tokens."""

    def __init__(self, input_tokens: int):
        self._input_tokens = input_tokens
        self.captured_kwargs: dict[str, Any] = {}
        self.messages = SimpleNamespace(count_tokens=self._count)

    def _count(self, **kwargs: Any):
        self.captured_kwargs = kwargs
        return SimpleNamespace(input_tokens=self._input_tokens)


class FakeCountingBedrockClient:
    """Mimics a boto3 bedrock-runtime client's count_tokens()."""

    def __init__(self, input_tokens: int):
        self._input_tokens = input_tokens
        self.captured_kwargs: dict[str, Any] = {}

    def count_tokens(self, **kwargs: Any) -> dict[str, Any]:
        self.captured_kwargs = kwargs
        return {"inputTokens": self._input_tokens}


def test_count_tokens_anthropic_returns_int():
    client = FakeCountingAnthropicClient(1219)
    assert count_tokens_anthropic(system_prompt="RUBRIC", client=client) == 1219


def test_count_tokens_anthropic_substitutes_nonempty_user_turn():
    """An empty user message is not a valid request, so the prefix-only measurement
    sends a one-character placeholder rather than "".
    """
    client = FakeCountingAnthropicClient(10)
    count_tokens_anthropic(system_prompt="RUBRIC", user_message="", client=client)
    assert client.captured_kwargs["messages"][0]["content"] == "."


def test_count_tokens_bedrock_sends_converse_shape_without_cachepoint():
    client = FakeCountingBedrockClient(1219)
    assert count_tokens_bedrock(system_prompt="RUBRIC", client=client) == 1219
    sent = client.captured_kwargs["input"]["converse"]
    assert sent["system"] == [{"text": "RUBRIC"}]
    # CountTokens measures the prefix; it does not simulate caching.
    assert not any("cachePoint" in block for block in sent["system"])


def test_preflight_uses_the_counter_and_the_table_together():
    client = FakeCountingBedrockClient(1219)
    p = preflight_cache(
        system_prompt="RUBRIC",
        model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        provider="bedrock",
        client=client,
    )
    assert p.prefix_tokens == 1219
    assert p.minimum == 4096
    assert p.will_cache is False


# --------------------------------------------------------------------------- #
# Cache diagnostics (beta, first-party only)
# --------------------------------------------------------------------------- #

class FakeBetaAnthropicClient:
    """Mimics anthropic.Anthropic.beta.messages.create for the diagnosis beta."""

    def __init__(self, usage: Any, diagnostics: Any = "DIAG"):
        self._usage = usage
        self._diagnostics = diagnostics
        self.captured_kwargs: dict[str, Any] = {}
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any):
        self.captured_kwargs = kwargs
        return SimpleNamespace(
            usage=self._usage,
            content=[SimpleNamespace(type="text", text="ok")],
            diagnostics=self._diagnostics,
            stop_reason="end_turn",
        )


def test_diagnose_sends_beta_flag_and_null_previous_id_on_first_turn():
    client = FakeBetaAnthropicClient(_anthropic_usage())
    diagnostics, usage = diagnose_anthropic_cache(
        system_prompt="STABLE", user_message="q", client=client
    )
    assert client.captured_kwargs["betas"] == ["cache-diagnosis-2026-04-07"]
    assert client.captured_kwargs["diagnostics"] == {"previous_message_id": None}
    assert diagnostics == "DIAG"
    assert usage.provider == "anthropic"


def test_diagnose_threads_previous_message_id():
    client = FakeBetaAnthropicClient(_anthropic_usage())
    diagnose_anthropic_cache(
        system_prompt="STABLE",
        user_message="q",
        previous_message_id="msg_123",
        client=client,
    )
    assert client.captured_kwargs["diagnostics"] == {"previous_message_id": "msg_123"}


def test_diagnose_returns_none_when_response_carries_no_diagnostics():
    """The field is a beta surface -- absence is returned as None, not an AttributeError."""
    client = FakeBetaAnthropicClient(_anthropic_usage(), diagnostics=None)
    diagnostics, _ = diagnose_anthropic_cache(
        system_prompt="STABLE", user_message="q", client=client
    )
    assert diagnostics is None


# --------------------------------------------------------------------------- #
# cached_anthropic_call_with_tools
# --------------------------------------------------------------------------- #

def _anthropic_tool(name: str) -> dict[str, Any]:
    """An Anthropic-shaped tool. Deliberately NOT interchangeable with `_tool` above."""
    return {
        "name": name,
        "description": f"{name} tool",
        "input_schema": {"type": "object", "properties": {}},
    }


def _tool_usage(**over: Any) -> Any:
    base = dict(input_tokens=10, output_tokens=5,
                cache_creation_input_tokens=0, cache_read_input_tokens=0)
    base.update(over)
    return SimpleNamespace(**base)


def test_anthropic_tools_marks_the_last_tool_and_does_not_mutate_input():
    """The breakpoint is a key inside the final tool, not an entry of its own.

    That is the whole shape difference from Bedrock, and getting it wrong in the Bedrock
    direction would post a nameless tool; getting the copying wrong would quietly attach a
    breakpoint to a schema the caller reuses elsewhere.
    """
    tools = [_anthropic_tool("search"), _anthropic_tool("calc")]
    client = FakeAnthropicClient(_tool_usage(cache_creation_input_tokens=2048))

    response, norm = cached_anthropic_call_with_tools(
        system_prompt="STABLE", user_message="q", tools=tools, client=client,
    )

    # The full response comes back, not the text: a tool-calling turn's output is the
    # tool_use block, and on a thinking model content[0] is neither.
    assert response.content[0].type == "thinking"
    assert norm.cache_write_tokens == 2048

    sent = client.captured_kwargs["tools"]
    assert len(sent) == 2  # no extra marker entry, unlike Bedrock's cachePoint
    assert sent[-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in sent[0]
    assert sent[-1]["name"] == "calc"  # still a valid tool, not replaced by a marker

    # The caller's own list and dicts must come back untouched.
    assert tools == [_anthropic_tool("search"), _anthropic_tool("calc")]


def test_anthropic_tools_system_breakpoint_toggle():
    tools = [_anthropic_tool("search")]
    client = FakeAnthropicClient(_tool_usage())

    cached_anthropic_call_with_tools(
        system_prompt="STABLE", user_message="q", tools=tools,
        cache_system=False, client=client,
    )
    system = client.captured_kwargs["system"]
    assert system == [{"type": "text", "text": "STABLE"}]
    # The tools prefix is cached either way -- that is why cache_system is the optional one.
    assert client.captured_kwargs["tools"][-1]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_tools_ttl_applies_to_both_breakpoints():
    tools = [_anthropic_tool("search")]
    client = FakeAnthropicClient(_tool_usage())

    cached_anthropic_call_with_tools(
        system_prompt="STABLE", user_message="q", tools=tools, ttl="1h", client=client,
    )
    sent = client.captured_kwargs
    assert sent["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert sent["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_anthropic_tools_effort_goes_inside_output_config():
    tools = [_anthropic_tool("search")]
    client = FakeAnthropicClient(_tool_usage())

    cached_anthropic_call_with_tools(
        system_prompt="STABLE", user_message="q", tools=tools,
        effort="low", client=client,
    )
    assert client.captured_kwargs["output_config"] == {"effort": "low"}
    assert "effort" not in client.captured_kwargs


def test_anthropic_tools_refuses_an_empty_catalogue():
    """`tools=[]` would place no breakpoint at all and report permanent zeros."""
    client = FakeAnthropicClient(_tool_usage())
    with pytest.raises(ValueError, match="no tool catalogue"):
        cached_anthropic_call_with_tools(
            system_prompt="STABLE", user_message="q", tools=[], client=client,
        )


# --------------------------------------------------------------------------- #
# stop_reason, threaded through every helper
# --------------------------------------------------------------------------- #

def test_a_truncated_call_and_an_empty_answer_are_the_same_string():
    """The reason the field exists, stated as a test.

    Both calls return "" and both were billed in full. One ran out of budget in
    the thinking blocks and never reached a text block; the other finished and had
    nothing to say. Nothing in the returned text separates them, and before
    `stop_reason` nothing in the usage record did either.
    """
    out_of_budget = FakeAnthropicClient(
        _anthropic_usage(), text=None, stop_reason="max_tokens"
    )
    said_nothing = FakeAnthropicClient(_anthropic_usage(), text="", stop_reason="end_turn")

    starved_text, starved = cached_anthropic_call(
        system_prompt="STABLE", user_message="q", client=out_of_budget
    )
    quiet_text, quiet = cached_anthropic_call(
        system_prompt="STABLE", user_message="q", client=said_nothing
    )

    assert starved_text == quiet_text == ""
    assert starved.truncated is True
    assert quiet.truncated is False
    assert quiet.stop_reason == "end_turn"


def test_bedrock_reads_stop_reason_from_beside_usage_not_from_inside_it():
    """Converse puts stopReason at the top level; usage has no such key.

    A normalizer handed only `response["usage"]` cannot reach it at all, which is
    why both normalizers now take the whole response.
    """
    client = FakeBedrockClient(_bedrock_response(stop_reason="max_tokens"))
    _text, norm = cached_bedrock_call(
        system_prompt="STABLE", user_message="q", client=client
    )
    assert norm.stop_reason == "max_tokens"
    assert norm.truncated is True
    # `raw` is still the USAGE record, not the response -- unchanged contract.
    assert "stopReason" not in norm.raw
    assert norm.raw["inputTokens"] == 10


def test_both_providers_spell_truncation_the_same_way():
    """One predicate covers both planes, and that is a checked fact, not a hope.

    Bedrock Converse's stopReason enum is snake_case and spells this `max_tokens`,
    exactly as the first-party API does -- read out of botocore's own service
    model rather than inferred from the direct API.
    """
    anthropic_side = FakeAnthropicClient(_anthropic_usage(), stop_reason="max_tokens")
    bedrock_side = FakeBedrockClient(_bedrock_response(stop_reason="max_tokens"))

    _t, a = cached_anthropic_call(system_prompt="S", user_message="q", client=anthropic_side)
    _u, b = cached_bedrock_call(system_prompt="S", user_message="q", client=bedrock_side)

    assert a.provider != b.provider
    assert a.truncated is b.truncated is True


def test_the_tools_helper_reports_it_too_so_the_two_are_not_asymmetric():
    tools = [_anthropic_tool("search")]
    client = FakeAnthropicClient(_tool_usage(), stop_reason="tool_use")
    response, norm = cached_anthropic_call_with_tools(
        system_prompt="STABLE", user_message="q", tools=tools, client=client
    )
    assert norm.stop_reason == "tool_use"
    assert norm.stop_reason == response.stop_reason
    assert norm.truncated is False


def test_diagnose_carries_the_stop_reason_from_the_beta_response():
    client = FakeBetaAnthropicClient(_anthropic_usage())
    _diagnostics, usage = diagnose_anthropic_cache(
        system_prompt="STABLE", user_message="q", client=client
    )
    assert usage.stop_reason == "end_turn"


def test_a_response_without_a_stop_reason_normalizes_to_none_rather_than_raising():
    """Defensive on purpose: the beta surfaces are where a field goes missing."""
    bare = SimpleNamespace(usage=_anthropic_usage(), content=[])
    assert core._anthropic_usage(bare).stop_reason is None
    assert core._bedrock_usage({"usage": {"inputTokens": 1}}).stop_reason is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
