"""elkins-llm-promptcache: shared prompt-caching helpers for Anthropic and Amazon Bedrock.

Public API:
    cached_anthropic_call        -- personal Anthropic API, cache_control ephemeral
    cached_anthropic_call_with_tools -- direct API with tool-schema caching
    cached_bedrock_call          -- Amazon Bedrock Converse API, cachePoint
    cached_bedrock_call_with_tools -- Bedrock Converse with tool-schema caching
    CacheUsage                  -- normalized cache-token accounting across both,
                                   plus stop_reason/.truncated, because a response
                                   cut off at max_tokens is billed in full and its
                                   text alone does not say so

The two *_with_tools helpers are counterparts, not copies: the direct API puts
cache_control INSIDE the last tool, Bedrock appends a separate cachePoint entry,
and the tool schemas themselves are snake_case on one and toolSpec-wrapped on the
other. Tools are not portable between them.

Measurement, because a cache that silently does not apply costs full price in silence:
    preflight_cache             -- will this prefix clear the model's minimum? (free)
    count_tokens_anthropic      -- provider token count, not a chars-per-token guess
    count_tokens_bedrock        -- same, via the Bedrock CountTokens API
    diagnose_anthropic_cache    -- the cache-diagnosis beta; first-party only
    CACHE_MINIMUMS              -- the per-model minimum prefix, as a checkable table
    Preflight                   -- a preflight verdict; will_cache is tri-state

Spend, because "it's working" and "it's paying for itself" are different claims:
    savings_from_usage          -- the counterfactual, from usage records; no credentials
    bedrock_token_totals        -- account-level corroboration from CloudWatch
    Rates                       -- prices that carry their own provenance
    Savings                     -- saved can be NEGATIVE, and that is the useful case
"""

from __future__ import annotations

from .core import (
    CACHE_MINIMUMS,
    CacheUsage,
    Preflight,
    cached_anthropic_call,
    cached_anthropic_call_with_tools,
    cached_bedrock_call,
    cached_bedrock_call_with_tools,
    count_tokens_anthropic,
    count_tokens_bedrock,
    diagnose_anthropic_cache,
    preflight_cache,
)
from .spend import (
    Rates,
    Savings,
    TokenTotals,
    bedrock_token_totals,
    savings_from_usage,
)

__version__ = "0.4.0"

__all__ = [
    "CACHE_MINIMUMS",
    "CacheUsage",
    "Preflight",
    "Rates",
    "Savings",
    "TokenTotals",
    "bedrock_token_totals",
    "savings_from_usage",
    "cached_anthropic_call",
    "cached_anthropic_call_with_tools",
    "cached_bedrock_call",
    "cached_bedrock_call_with_tools",
    "count_tokens_anthropic",
    "count_tokens_bedrock",
    "diagnose_anthropic_cache",
    "preflight_cache",
]
