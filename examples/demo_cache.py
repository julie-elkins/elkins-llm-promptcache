"""Runnable demo: show prompt caching write-then-hit on a real provider.

Usage:
    # Personal Anthropic API (needs ANTHROPIC_API_KEY in env or .env):
    uv run python examples/demo_cache.py anthropic

    # Amazon Bedrock (needs AWS credentials + model access in the region):
    uv run python examples/demo_cache.py bedrock

The demo makes TWO identical calls a moment apart. On the first call you should
see a cache WRITE (cache_write > 0, cache_read == 0). On the second, within the
TTL, you should see a cache HIT (cache_read > 0).

IMPORTANT: caching only engages above the per-checkpoint minimum token
threshold, so this demo uses a deliberately LONG system prompt. If you still see
zeros, the prompt is under the model's minimum (Bedrock Opus needs >= 4096).
"""

from __future__ import annotations

import sys

from elkins_llm_promptcache import cached_anthropic_call, cached_bedrock_call


# A long, stable system prompt. Repeated to comfortably clear the caching
# minimums (Bedrock Sonnet >= 1024 tokens/checkpoint). Padding text is fine —
# what matters for the demo is that the prefix is large and identical between
# the two calls.
LONG_SYSTEM_PROMPT = (
    "You are an AI assistant tasked with analyzing literary works. Your goal is "
    "to provide insightful commentary on themes, characters, and writing style. "
    "Be precise, cite textual evidence, and avoid plot summary unless asked. "
) * 40

USER_QUESTION = "Analyze the major themes in 'Pride and Prejudice'."


def run_anthropic() -> None:
    print("=== Anthropic (personal API) ===")
    print("Call 1 (expect WRITE):")
    _, u1 = cached_anthropic_call(system_prompt=LONG_SYSTEM_PROMPT, user_message=USER_QUESTION)
    print("  " + u1.summary())

    print("Call 2 (expect HIT):")
    _, u2 = cached_anthropic_call(system_prompt=LONG_SYSTEM_PROMPT, user_message=USER_QUESTION)
    print("  " + u2.summary())

    _verdict(u1, u2)


def run_bedrock() -> None:
    print("=== Amazon Bedrock (Converse API) ===")
    print("Call 1 (expect WRITE):")
    _, u1 = cached_bedrock_call(system_prompt=LONG_SYSTEM_PROMPT, user_message=USER_QUESTION)
    print("  " + u1.summary())

    print("Call 2 (expect HIT):")
    _, u2 = cached_bedrock_call(system_prompt=LONG_SYSTEM_PROMPT, user_message=USER_QUESTION)
    print("  " + u2.summary())

    _verdict(u1, u2)


def _verdict(u1, u2) -> None:
    if u2.cache_hit:
        print("\n✅ Cache HIT on the second call — caching is working.")
    elif u1.cache_write_tokens == 0:
        print(
            "\n⚠️  No cache write on call 1. The system prompt is likely under the "
            "per-checkpoint minimum token threshold, so nothing was cached. "
            "Lengthen the prompt and retry."
        )
    else:
        print(
            "\n⚠️  Wrote to cache but no read on call 2. Possible causes: TTL expired "
            "between calls, a cross-Region inference profile wrote to a different "
            "Region's cache, or the prefix differed byte-for-byte."
        )


def main() -> int:
    provider = sys.argv[1] if len(sys.argv) > 1 else ""
    if provider == "anthropic":
        run_anthropic()
    elif provider == "bedrock":
        run_bedrock()
    else:
        print(__doc__)
        print("Specify a provider: 'anthropic' or 'bedrock'.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
