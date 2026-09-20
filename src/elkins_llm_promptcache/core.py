"""Shared prompt-caching helpers for Anthropic (direct API) and Amazon Bedrock.

Two access paths, one mental model:

    Personal Anthropic API      ->  anthropic SDK, cache_control={"type": "ephemeral"}
    Amazon Bedrock              ->  boto3 Converse API, {"cachePoint": {"type": "default"}}

Both providers cache a *stable prefix* server-side and read it back cheaply on
subsequent calls within a short TTL. The cache is scoped to the account
(Anthropic org / AWS account + Region) -- there is nothing local to build or
share. What this module shares is the *pattern*: put stable content first,
mark one cache breakpoint after the largest stable block, keep the dynamic
question after it.

Best practice (identical on both providers):
  * Cache the static, not the dynamic: system prompts, tool schemas, long docs.
  * Order stable -> dynamic (tools -> system -> context -> user query). Any
    change before a breakpoint invalidates the whole cached prefix (byte-exact
    prefix match).
  * One breakpoint usually suffices (~20-block lookback from the marker).
  * Mind the per-checkpoint minimum token thresholds, or nothing caches
    (no error, just zeros in the usage fields). The minimum is NOT monotonic
    across generations, and it is a property of the model, not the platform --
    the same numbers apply on Bedrock as on the direct API:
        -  512: Opus 5, Fable 5/5.1, Mythos 5/5.1
        - 1024: Opus 4.8, Sonnet 5, Sonnet 4.6, Sonnet 4.5
        - 2048: Opus 4.7, Haiku 3.5
        - 4096: Opus 4.6, Opus 4.5, Haiku 4.5
    Note the trap: a 3K-token prefix caches on Opus 5 and Sonnet 4.5 and
    silently will not on Opus 4.6 or Haiku 4.5.
  * Always inspect the returned CacheUsage to confirm hits and catch silent
    regressions.

Neither SDK is a hard dependency at import time; each backend is imported
lazily inside its own function, so a project that only uses one provider need
not install the other. Install extras accordingly:

    uv add "elkins-llm-promptcache[anthropic]"   # personal Anthropic API
    uv add "elkins-llm-promptcache[bedrock]"     # Amazon Bedrock
    uv add "elkins-llm-promptcache[all]"         # both
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


__all__ = [
    "CACHE_MINIMUMS",
    "CacheUsage",
    "Preflight",
    "cached_anthropic_call",
    "cached_anthropic_call_with_tools",
    "cached_bedrock_call",
    "cached_bedrock_call_with_tools",
    "count_tokens_anthropic",
    "count_tokens_bedrock",
    "diagnose_anthropic_cache",
    "preflight_cache",
]


# The per-checkpoint minimum cacheable prefix, in tokens, as an executable table rather
# than prose. Below the minimum, caching no-ops SILENTLY -- no error, no warning, just
# zeros in both usage counters -- which is why this is checkable code and not a comment.
#
# The keys are substrings matched against a normalized model string, so one entry covers
# the bare Anthropic id, the Bedrock `us.`/`global.` inference profile, and the dated
# `-v1:0` suffix. Order matters: the list is scanned top to bottom and the first hit wins,
# so the more specific generation goes above the looser prefix that would also match it.
#
# The minimum is a property of the MODEL, not the platform -- the same numbers apply on
# Bedrock as on the direct API -- and it is NOT monotonic across generations. Opus 5 needs
# 512 and Opus 4.6 needs eight times that, so "it cached on Opus 5" proves nothing about
# the model you switch to.
CACHE_MINIMUMS: tuple[tuple[str, int], ...] = (
    ("opus-4-5", 4096),
    ("opus-4-6", 4096),
    ("haiku-4-5", 4096),
    ("opus-4-7", 2048),
    ("haiku-3-5", 2048),
    ("opus-4-8", 1024),
    ("sonnet-4-5", 1024),
    ("sonnet-4-6", 1024),
    ("sonnet-5", 1024),
    ("opus-5", 512),
    ("fable-5", 512),
    ("mythos-5", 512),
)


def _cache_minimum(model: str) -> int | None:
    """Return the minimum cacheable prefix for ``model``, or None if it is not known.

    None means "no rule matched", never "no minimum". Reporting an unknown model as
    cacheable is the failure this function exists to avoid: a wrong "will cache" sends
    you looking for a bug in the breakpoint placement, when the real answer is that
    nobody has checked this model's threshold.
    """
    normalized = model.lower().replace(".", "-").replace("_", "-")
    for needle, minimum in CACHE_MINIMUMS:
        if needle in normalized:
            return minimum
    return None


@dataclass(frozen=True)
class CacheUsage:
    """Normalized cache accounting across both providers.

    The two SDKs name their token fields differently; this flattens them into
    one shape so calling code (and dashboards/logs) can treat them uniformly.

    Attributes:
        input_tokens: Non-cached input tokens billed at full price.
        output_tokens: Generated output tokens.
        cache_write_tokens: Tokens written to cache on this call (first/miss).
            Anthropic: cache_creation_input_tokens. Bedrock: cacheWriteInputTokens.
        cache_read_tokens: Tokens served from cache on this call (a hit).
            Anthropic: cache_read_input_tokens. Bedrock: cacheReadInputTokens.
        provider: "anthropic" or "bedrock".
        raw: The provider's original usage object/dict, for anything not flattened.
            Note this is the USAGE record, not the whole response -- which is why
            ``stop_reason`` is a field of its own rather than something a caller
            could dig out of here.
        stop_reason: Why generation stopped, verbatim from the provider, or None
            if it did not report one -- the SDK types this field as optional
            because a streamed message carries no reason until the final event,
            so None is a real wire value and not only this field's default.
            Carried on a cache-accounting object
            because the text-returning helpers hand back a string, and without
            it a response truncated at ``max_tokens`` is indistinguishable from
            one the model genuinely had nothing to say to -- both arrive as a
            short string or an empty one, and both are billed in full. The two
            providers agree on the spelling that matters: Converse's own enum
            (checked in botocore, not assumed from the direct API) uses
            snake_case and spells truncation ``max_tokens`` exactly as the
            first-party API does. They diverge elsewhere -- Bedrock adds
            ``guardrail_intervened`` and ``content_filtered``, the direct API has
            ``refusal`` and ``pause_turn`` -- so compare against a known value,
            never assume the complement of "end_turn" means success.
    """

    input_tokens: int
    output_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    provider: str
    raw: Any
    stop_reason: str | None = None

    @property
    def cache_hit(self) -> bool:
        """True if any tokens were read from cache on this call."""
        return self.cache_read_tokens > 0

    @property
    def truncated(self) -> bool:
        """True if generation was cut off by ``max_tokens`` rather than finishing.

        False when ``stop_reason`` is None, which means the provider did not
        report one -- not that the call stopped cleanly. If you need to tell
        "unreported" from "finished", test ``stop_reason is None`` yourself.

        This is the OUTPUT limit only. Both providers also define
        ``model_context_window_exceeded``, which is the input side of the same
        family and is not reported here -- a route that hit it will read as
        ``truncated is False`` with a short answer, so check ``stop_reason``
        itself before concluding a call completed normally.
        """
        return self.stop_reason == "max_tokens"

    def summary(self) -> str:
        """One-line human-readable summary for logs."""
        state = "HIT" if self.cache_hit else ("WRITE" if self.cache_write_tokens else "no-cache")
        line = (
            f"[{self.provider}] {state} | "
            f"in={self.input_tokens} out={self.output_tokens} "
            f"cache_write={self.cache_write_tokens} cache_read={self.cache_read_tokens}"
        )
        # Only the truncating reason is appended. A line that ended in
        # "stop=end_turn" on every healthy call is a line nobody reads, which is
        # how the one saying max_tokens gets skimmed past with the rest.
        if self.truncated:
            line += " | TRUNCATED at max_tokens"
        return line


def _anthropic_usage(response: Any) -> CacheUsage:
    """Normalize an anthropic message response into a CacheUsage.

    Takes the whole response rather than ``response.usage``: ``stop_reason`` is a
    field of the response and the usage object cannot see it. Passing one
    argument is what stops a call site from filling in the token counts and
    silently leaving the stop reason None.
    """
    usage = getattr(response, "usage", None)
    return CacheUsage(
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        provider="anthropic",
        raw=usage,
        stop_reason=getattr(response, "stop_reason", None),
    )


def _bedrock_usage(response: dict[str, Any]) -> CacheUsage:
    """Normalize a Bedrock Converse response dict into a CacheUsage.

    Takes the whole response for the same reason as ``_anthropic_usage``:
    ``stopReason`` is a sibling of ``usage``, not a member of it.
    """
    usage = response.get("usage") or {}
    return CacheUsage(
        input_tokens=int(usage.get("inputTokens", 0) or 0),
        output_tokens=int(usage.get("outputTokens", 0) or 0),
        cache_write_tokens=int(usage.get("cacheWriteInputTokens", 0) or 0),
        cache_read_tokens=int(usage.get("cacheReadInputTokens", 0) or 0),
        provider="bedrock",
        raw=usage,
        stop_reason=response.get("stopReason"),
    )


def _bedrock_text(response: dict[str, Any]) -> str:
    """Extract the first text block from a Bedrock Converse response."""
    output_message = response.get("output", {}).get("message", {})
    for block in output_message.get("content", []):
        if "text" in block:
            return block["text"]
    return ""


def cached_anthropic_call(
    *,
    system_prompt: str,
    user_message: str,
    model: str = "claude-opus-5",
    max_tokens: int = 1024,
    ttl: str | None = None,
    effort: str | None = None,
    client: Any | None = None,
) -> tuple[str, CacheUsage]:
    """Call the personal Anthropic API with an explicit cache breakpoint on the system prompt.

    The system prompt is sent as a single text block carrying
    ``cache_control={"type": "ephemeral"}``. Everything up to and including that
    block (tools + system, in canonical order) is cached; the user message stays
    dynamic after it.

    Args:
        system_prompt: The stable instruction text to cache. Must clear the
            model's minimum token threshold (512 on the default Opus 5; see the
            module docstring) or caching silently no-ops. ``preflight_cache``
            checks this before you spend anything.
        user_message: The dynamic user turn (not cached).
        model: Anthropic model id. Defaults to "claude-opus-5".
        max_tokens: Max output tokens -- and on a thinking-by-default model, which the
            default Opus 5 is, the thinking blocks are drawn from this same budget.
            1024 is therefore a floor for a short answer rather than a comfortable
            default: a call that spends it all on thinking returns no text block at
            all, and this function reports that as an empty string. It is a real
            response that was billed in full, not a refusal and not an error --
            check ``usage.truncated`` to tell it apart from an answer that simply
            was empty, because the returned string cannot. Pass a larger budget for
            anything non-trivial.
        ttl: Optional cache TTL, ``"5m"`` (the default when None) or ``"1h"``.
            The longer TTL costs more to write and nothing more to read, so it
            pays whenever calls against one prefix are spread more than five
            minutes apart -- an interactive session, or a batch slow enough that
            the 5m window expires between items. This mirrors the ``ttl``
            argument the Bedrock helpers already took; it was missing here.
        effort: Optional ``output_config.effort`` -- one of "low", "medium",
            "high" (the default when None), "xhigh", "max". This is the first
            cost lever AFTER caching and it is a quality tradeoff rather than a
            free win: it moves thinking depth and total token spend within one
            model. Classification and judge-style routes often hold quality at
            "low"/"medium"; coding and long-horizon agentic work do not. Measure
            on real requests before lowering a default.
        client: An ``anthropic.Anthropic`` instance. If None, one is constructed
            (which reads ANTHROPIC_API_KEY from the environment / loaded .env).

    Returns:
        (text, usage): the model's text output and a normalized CacheUsage. An
        empty ``text`` with ``usage.truncated`` True means the budget ran out
        before any text block was produced -- see ``max_tokens`` above.

    Raises:
        RuntimeError: If the anthropic SDK is not installed.
    """
    if client is None:
        client = _make_anthropic_client()

    cache_control: dict[str, Any] = {"type": "ephemeral"}
    if ttl is not None:
        cache_control["ttl"] = ttl

    extra: dict[str, Any] = {}
    if effort is not None:
        # Note this goes INSIDE output_config, not at the top level. Changing effort
        # mid-conversation invalidates the messages cache on most models, so treat it
        # as a per-route setting rather than something to vary per call.
        extra["output_config"] = {"effort": effort}

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=[
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": cache_control,
            }
        ],
        messages=[{"role": "user", "content": user_message}],
        **extra,
    )

    # Match on block type rather than indexing: thinking is ON BY DEFAULT on
    # Opus 5 (this function's default model), so content[0] is routinely a
    # ThinkingBlock, which has .thinking and no .text -- indexing raises
    # AttributeError on a call that otherwise succeeded and was billed.
    text = next((b.text for b in response.content if b.type == "text"), "")
    return text, _anthropic_usage(response)


def cached_anthropic_call_with_tools(
    *,
    system_prompt: str,
    user_message: str,
    tools: Sequence[dict[str, Any]],
    model: str = "claude-opus-5",
    max_tokens: int = 1024,
    ttl: str | None = None,
    effort: str | None = None,
    cache_system: bool = True,
    client: Any | None = None,
) -> tuple[Any, CacheUsage]:
    """Call the direct Anthropic API with tool-definition caching (the big agentic win).

    The first-party counterpart to ``cached_bedrock_call_with_tools``, and the shape
    differs in one way that matters: on the direct API the breakpoint goes *on* the last
    tool definition, as a ``cache_control`` key inside it. There is no standalone marker
    entry -- Bedrock's separate ``{"cachePoint": ...}`` list element has no equivalent
    here, and adding one would send the API a tool with no name.

    Tool schemas are large and stable, and in canonical order they render *before*
    system and messages, so marking the last tool caches the entire catalogue. For an
    agentic loop that resends the same tools every turn this is usually a bigger win
    than caching the system prompt alone.

    Args:
        system_prompt: Stable system text. Gets its own breakpoint when ``cache_system``
            is True, which is a second of the four available slots.
        user_message: The dynamic user turn (not cached).
        tools: Anthropic-shaped tool definitions, each
            ``{"name": ..., "description": ..., "input_schema": {...}}``. Note the
            snake_case: these are NOT Bedrock's ``{"toolSpec": {..., "inputSchema":
            {"json": ...}}}`` entries, and passing Bedrock ones here fails on a missing
            ``name`` rather than on anything that mentions caching. The breakpoint is
            added to the last entry automatically -- do not include it yourself.
        model: Anthropic model id. Defaults to "claude-opus-5".
        max_tokens: Max output tokens. On a thinking-by-default model this budget is
            shared with the thinking blocks; see ``cached_anthropic_call``.
        ttl: Optional cache TTL, ``"5m"`` (the default when None) or ``"1h"``. Applied
            to both breakpoints. When TTLs are mixed, the longer must come first.
        effort: Optional ``output_config.effort``. Changing it invalidates the cache on
            most models, so set it per route rather than per call.
        cache_system: Also mark the system block. Leave True unless you are short of
            breakpoint slots -- the tools prefix is cached either way.
        client: An ``anthropic.Anthropic`` instance. If None, one is constructed.

    Returns:
        (response, usage): the FULL response object -- so you can read the ``tool_use``
        blocks -- and a normalized CacheUsage, whose ``stop_reason`` mirrors the
        response's. Deliberately not the text, because a tool-calling turn's useful
        output is the tool_use block, and on a thinking model ``content[0]`` is a
        ThinkingBlock rather than either of them.

    Raises:
        RuntimeError: If the anthropic SDK is not installed.
        ValueError: If ``tools`` is empty, which would cache nothing at all.
    """
    if client is None:
        client = _make_anthropic_client()

    if not tools:
        # Not merely useless: `tools=[]` would place no breakpoint anywhere and the call
        # would look like a configured cache returning permanent zeros.
        raise ValueError(
            "tools is empty, so there is no tool catalogue to cache. Use "
            "cached_anthropic_call for a system-prompt-only breakpoint."
        )

    cache_control: dict[str, Any] = {"type": "ephemeral"}
    if ttl is not None:
        cache_control["ttl"] = ttl

    # Copy the list AND rebuild its last element. `list(tools)` alone would leave the
    # caller's own final tool dict shared, and writing cache_control into it would
    # attach a breakpoint to a schema they may well reuse in another request.
    tool_entries: list[dict[str, Any]] = list(tools)
    tool_entries[-1] = {**tool_entries[-1], "cache_control": dict(cache_control)}

    system_blocks: list[dict[str, Any]] = [{"type": "text", "text": system_prompt}]
    if cache_system:
        system_blocks[-1]["cache_control"] = dict(cache_control)

    extra: dict[str, Any] = {}
    if effort is not None:
        extra["output_config"] = {"effort": effort}

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        tools=tool_entries,
        system=system_blocks,
        messages=[{"role": "user", "content": user_message}],
        **extra,
    )

    return response, _anthropic_usage(response)


def cached_bedrock_call(
    *,
    system_prompt: str,
    user_message: str,
    model_id: str = "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region: str = "us-west-2",
    max_tokens: int = 1024,
    ttl: str | None = None,
    client: Any | None = None,
) -> tuple[str, CacheUsage]:
    """Call Amazon Bedrock via the Converse API with a cachePoint after the system prompt.

    The system field is a list: the stable text block, then a standalone
    ``{"cachePoint": {"type": "default"}}`` marker. Bedrock caches everything
    before the marker and reads it back on subsequent calls within the TTL.

    Args:
        system_prompt: Stable instruction text to cache. Must clear the model's
            per-checkpoint threshold -- 1024 for the default Sonnet 4.5, but see
            the module docstring: the threshold tracks the model, not the
            platform, so "Opus" is not one number (512 on Opus 5, 4096 on
            Opus 4.6/4.5).
        user_message: Dynamic user turn (not cached).
        model_id: Bedrock model id / inference profile. Defaults to the
            Sonnet 4.5 cross-Region profile.
        region: AWS Region for the bedrock-runtime client.
        max_tokens: Max output tokens.
        ttl: Optional cache TTL, e.g. "1h". Requires boto3 >= 1.43.0. When None,
            the account/model default (5 minutes) applies. NOTE: if you mix TTLs
            across multiple checkpoints, longer TTLs must precede shorter ones.
        client: A boto3 ``bedrock-runtime`` client. If None, one is constructed
            for ``region`` using the default AWS credential chain.

    Returns:
        (text, usage): the model's text output and a normalized CacheUsage. As on
        the first-party helper, an empty ``text`` with ``usage.truncated`` True is a
        response that ran out of budget rather than one with nothing to say.

    Raises:
        RuntimeError: If boto3 is not installed.
    """
    if client is None:
        client = _make_bedrock_client(region)

    cache_point: dict[str, Any] = {"type": "default"}
    if ttl is not None:
        # ttl in cachePoint requires boto3 >= 1.43.0.
        cache_point["ttl"] = ttl

    system_blocks: Sequence[dict[str, Any]] = [
        {"text": system_prompt},
        {"cachePoint": cache_point},
    ]

    response = client.converse(
        modelId=model_id,
        system=list(system_blocks),
        messages=[{"role": "user", "content": [{"text": user_message}]}],
        inferenceConfig={"maxTokens": max_tokens},
    )

    return _bedrock_text(response), _bedrock_usage(response)


def cached_bedrock_call_with_tools(
    *,
    system_prompt: str,
    user_message: str,
    tools: Sequence[dict[str, Any]],
    model_id: str = "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region: str = "us-west-2",
    max_tokens: int = 1024,
    ttl: str | None = None,
    cache_system: bool = True,
    client: Any | None = None,
) -> tuple[dict[str, Any], CacheUsage]:
    """Call Bedrock Converse with tool-definition caching (the big agentic win).

    Tool schemas are large and stable, and in canonical order they render
    *before* system and messages -- so a cachePoint at the end of the tools
    array caches the entire tool catalogue (and, if ``cache_system`` is True, a
    second breakpoint additionally caches the system prompt). For agentic loops
    that resend the same toolConfig every turn, this is usually a bigger win
    than caching the system prompt alone.

    The toolConfig is built as::

        {
            "tools": [
                {"toolSpec": {...}},          # your tools, unchanged
                ...,
                {"cachePoint": {"type": "default"}},   # caches all tools above
            ]
        }

    Args:
        system_prompt: Stable system text. Cached with its own breakpoint when
            ``cache_system`` is True.
        user_message: Dynamic user turn (not cached).
        tools: A sequence of Bedrock Converse tool entries, each normally shaped
            ``{"toolSpec": {"name": ..., "description": ..., "inputSchema": {...}}}``.
            The cachePoint is appended after the last one automatically -- do not
            include it yourself.
        model_id: Bedrock model id / inference profile.
        region: AWS Region for the bedrock-runtime client.
        max_tokens: Max output tokens.
        ttl: Optional cache TTL, e.g. "1h" (boto3 >= 1.43.0). Applied to both the
            tools breakpoint and, when enabled, the system breakpoint. When you
            mix TTLs, longer must precede shorter.
        cache_system: Also place a cachePoint after the system prompt. Uses a
            second of the 4 available breakpoint slots.
        client: A boto3 ``bedrock-runtime`` client. If None, one is constructed.

    Returns:
        (response, usage): the FULL Converse response dict (so you can inspect
        tool-use blocks) and a normalized CacheUsage, whose ``stop_reason`` mirrors
        the response's ``stopReason``. This differs from the text-only helpers
        because a tool-calling turn's useful output is usually the tool_use block,
        not a text string.

    Raises:
        RuntimeError: If boto3 is not installed.
    """
    if client is None:
        client = _make_bedrock_client(region)

    cache_point: dict[str, Any] = {"type": "default"}
    if ttl is not None:
        cache_point["ttl"] = ttl

    # Tools render first in canonical order; the trailing cachePoint caches the
    # whole tool catalogue. Copy the caller's list so we don't mutate it.
    tool_entries: list[dict[str, Any]] = list(tools)
    tool_entries.append({"cachePoint": dict(cache_point)})
    tool_config: dict[str, Any] = {"tools": tool_entries}

    system_blocks: list[dict[str, Any]] = [{"text": system_prompt}]
    if cache_system:
        system_blocks.append({"cachePoint": dict(cache_point)})

    response = client.converse(
        modelId=model_id,
        system=system_blocks,
        toolConfig=tool_config,
        messages=[{"role": "user", "content": [{"text": user_message}]}],
        inferenceConfig={"maxTokens": max_tokens},
    )

    return response, _bedrock_usage(response)


def _make_bedrock_client(region: str) -> Any:
    """Construct a boto3 bedrock-runtime client, with a helpful error if missing."""
    try:
        import boto3  # lazy import
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise RuntimeError(
            'boto3 not installed. Run: uv add "elkins-llm-promptcache[bedrock]" '
            "(or pip install 'boto3>=1.43.0')"
        ) from exc
    return boto3.client("bedrock-runtime", region_name=region)


def _make_anthropic_client() -> Any:
    """Construct an ``anthropic.Anthropic`` client, with a helpful error if missing.

    The zero-argument constructor resolves credentials itself, in this order:
    ANTHROPIC_API_KEY, then ANTHROPIC_AUTH_TOKEN, then an ``ant auth login`` profile,
    then workload identity, then the default on-disk profile. An *empty* API key export
    is not a fall-through -- it wins the race and then fails as a 401, so an unexplained
    401 is worth checking against `env | grep ANTHROPIC` before it is blamed on the key.
    """
    try:
        import anthropic  # lazy import
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise RuntimeError(
            'anthropic SDK not installed. Run: uv add "elkins-llm-promptcache[anthropic]" '
            "(or pip install anthropic)"
        ) from exc
    return anthropic.Anthropic()


# ---------------------------------------------------------------------------
# Measurement: count before you pay, and diagnose instead of guessing.
#
# The expensive failure with prompt caching is not a wrong answer, it is a silent
# no-op: a prefix under the model's minimum caches nothing, raises nothing, and
# bills every call at full price. These three helpers exist so that state is
# observable before and after a run rather than inferred from a bill.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Preflight:
    """Whether a prefix can cache on a given model, decided before any call is billed.

    Attributes:
        model: The model string that was checked.
        prefix_tokens: Measured token count of the cacheable prefix (from the
            provider's own counter, never a characters-per-token rule of thumb --
            those run 1.5-3x wrong on short structured prompts).
        minimum: The model's minimum cacheable prefix, or None if this model is not
            in CACHE_MINIMUMS.
        provider: "anthropic" or "bedrock".
    """

    model: str
    prefix_tokens: int
    minimum: int | None
    provider: str

    @property
    def will_cache(self) -> bool | None:
        """True / False, or None when the model's minimum is unknown.

        None is not False. It means this model has no entry in CACHE_MINIMUMS and the
        question has not been answered -- treat it as "go and measure", not as "fine".
        """
        if self.minimum is None:
            return None
        return self.prefix_tokens >= self.minimum

    def summary(self) -> str:
        """One-line human-readable verdict for logs."""
        if self.minimum is None:
            return (
                f"[{self.provider}] UNKNOWN | {self.model} is not in CACHE_MINIMUMS; "
                f"prefix={self.prefix_tokens} tokens, minimum unverified"
            )
        verdict = "WILL CACHE" if self.will_cache else "WILL SILENTLY NOT CACHE"
        return (
            f"[{self.provider}] {verdict} | {self.model} | "
            f"prefix={self.prefix_tokens} minimum={self.minimum}"
        )


def count_tokens_anthropic(
    *,
    system_prompt: str,
    user_message: str = "",
    model: str = "claude-opus-5",
    client: Any | None = None,
) -> int:
    """Count input tokens via the Anthropic count_tokens endpoint. Free, and not a guess.

    Use this instead of a characters-per-token ratio. The ratio is wrong in the
    direction that matters: per-request accounting includes more than the visible text,
    so a textbook 4-chars-per-token rule can understate a short structured prompt by 3x
    and put an estimate on the wrong side of a caching threshold.

    Args:
        system_prompt: The stable prefix text.
        user_message: Optional dynamic turn. Pass "" to measure the prefix alone, which
            is the number that has to clear the caching minimum.
        model: Anthropic model id -- counts are tokenizer-specific, so pass the model
            you will actually call.
        client: An ``anthropic.Anthropic`` instance, or None to construct one.

    Returns:
        Input token count.
    """
    if client is None:
        client = _make_anthropic_client()

    response = client.messages.count_tokens(
        model=model,
        system=[{"type": "text", "text": system_prompt}],
        messages=[{"role": "user", "content": user_message or "."}],
    )
    return int(response.input_tokens)


def count_tokens_bedrock(
    *,
    system_prompt: str,
    user_message: str = "",
    model_id: str = "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region: str = "us-west-2",
    client: Any | None = None,
) -> int:
    """Count input tokens via the Bedrock runtime CountTokens API. Free, and not a guess.

    The Converse-shaped input mirrors what ``cached_bedrock_call`` sends, minus the
    cachePoint marker -- CountTokens measures the prefix, it does not simulate caching.

    Args:
        system_prompt: The stable prefix text.
        user_message: Optional dynamic turn. Pass "" to measure the prefix alone.
        model_id: Bedrock model id / inference profile.
        region: AWS Region for the bedrock-runtime client.
        client: A boto3 ``bedrock-runtime`` client, or None to construct one.

    Returns:
        Input token count.
    """
    if client is None:
        client = _make_bedrock_client(region)

    response = client.count_tokens(
        modelId=model_id,
        input={
            "converse": {
                "system": [{"text": system_prompt}],
                "messages": [{"role": "user", "content": [{"text": user_message or "."}]}],
            }
        },
    )
    return int(response["inputTokens"])


def preflight_cache(
    *,
    system_prompt: str,
    model: str = "claude-opus-5",
    provider: str = "anthropic",
    region: str = "us-west-2",
    client: Any | None = None,
) -> Preflight:
    """Answer "will this prefix actually cache" before spending anything on finding out.

    Measures the prefix with the provider's own token counter and compares it against
    CACHE_MINIMUMS. This is the check that would have caught the Haiku 4.5 case in
    llm-eval-validity, where a rubric cached on Sonnet 5, silently did not on Haiku, and
    the cost model was wrong for the cheaper model specifically.

    Args:
        system_prompt: The stable prefix whose size is in question.
        model: Anthropic model id or Bedrock model id / inference profile.
        provider: "anthropic" or "bedrock" -- selects which counter to call.
        region: AWS Region, used for the bedrock provider only.
        client: An existing provider client, or None to construct one.

    Returns:
        A Preflight. Read ``will_cache``, and treat None as unanswered.

    Raises:
        ValueError: If ``provider`` is neither "anthropic" nor "bedrock".
    """
    if provider == "anthropic":
        tokens = count_tokens_anthropic(
            system_prompt=system_prompt, model=model, client=client
        )
    elif provider == "bedrock":
        tokens = count_tokens_bedrock(
            system_prompt=system_prompt, model_id=model, region=region, client=client
        )
    else:
        raise ValueError(f'provider must be "anthropic" or "bedrock", got {provider!r}')

    return Preflight(
        model=model,
        prefix_tokens=tokens,
        minimum=_cache_minimum(model),
        provider=provider,
    )


def diagnose_anthropic_cache(
    *,
    system_prompt: str,
    user_message: str,
    model: str = "claude-opus-5",
    max_tokens: int = 1024,
    previous_message_id: str | None = None,
    client: Any | None = None,
) -> tuple[Any, CacheUsage]:
    """Ask the API why a cache missed, instead of bisecting the prompt to find out.

    Wraps the cache-diagnosis beta, which reports what happened to the cached prefix on
    this request rather than only the token counters. It is FIRST-PARTY ONLY -- there is
    no Bedrock equivalent, so a cache mystery on Bedrock is still debugged through the
    usage fields and CloudWatch.

    Because the response shape is a beta surface this returns the ``diagnostics`` object
    verbatim rather than parsing fields out of it: read one real response before writing
    a reader against it.

    Args:
        system_prompt: The stable prefix, sent with a breakpoint as usual.
        user_message: The dynamic turn.
        model: Anthropic model id.
        max_tokens: Max output tokens.
        previous_message_id: None on the first turn; on later turns pass the ``id`` of
            the previous response so the diagnosis can compare against it.
        client: An ``anthropic.Anthropic`` instance, or None to construct one.

    Returns:
        (diagnostics, usage): the raw ``response.diagnostics`` object and a normalized
        CacheUsage from the same call.
    """
    if client is None:
        client = _make_anthropic_client()

    response = client.beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        betas=["cache-diagnosis-2026-04-07"],
        diagnostics={"previous_message_id": previous_message_id},
        system=[
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_message}],
    )

    return getattr(response, "diagnostics", None), _anthropic_usage(response)
