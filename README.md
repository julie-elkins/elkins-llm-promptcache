# elkins-llm-promptcache

Shared prompt-caching helpers for **Anthropic (direct API)** and **Amazon Bedrock** — one mental model, two providers.

Both providers cache a *stable prefix* server-side and read it back cheaply on subsequent calls within a short TTL. There is nothing local to build or share. What this package standardizes is the **pattern** and the **usage accounting**.

Scope is finer than "the account", and it matters when a cache mysteriously never hits: on the direct API a cache belongs to a **workspace**, so several keys in one workspace share it and one workload split across two workspaces gets two caches that never read each other's. On Bedrock it is the organization plus Region. Caching is a property of the **request**, never of the key — no key carries a caching attribute, and a caching problem is never fixed by issuing a new one.

## Install

Not on PyPI — install from git, and pin a tag so a consumer's behaviour doesn't change
when this repo does. Both SDKs are optional and imported lazily, so install only the
extra you use:

```bash
uv add "elkins-llm-promptcache[anthropic] @ git+https://github.com/julie-elkins/elkins-llm-promptcache@v0.4.0"
uv add "elkins-llm-promptcache[bedrock] @ git+https://github.com/julie-elkins/elkins-llm-promptcache@v0.4.0"
uv add "elkins-llm-promptcache[all] @ git+https://github.com/julie-elkins/elkins-llm-promptcache@v0.4.0"
```

`[anthropic]` is the direct-API path, `[bedrock]` the Amazon Bedrock path, `[all]` both.

From another local project, during development:

```bash
uv add --editable ../elkins-llm-promptcache
```

`--editable` is for developing this package, not for depending on it. A consumer that
installs it editable picks up every uncommitted edit in the working tree, which is how an
unrelated experiment ends up changing another project's behaviour. Depend on a tag.

## Usage

```python
from elkins_llm_promptcache import cached_anthropic_call, cached_bedrock_call

# Personal Anthropic API
text, usage = cached_anthropic_call(
    system_prompt=LONG_STABLE_PROMPT,   # must clear the token minimum to actually cache
    user_message="Analyze the major themes in 'Pride and Prejudice'.",
)
print(usage.summary())   # [anthropic] WRITE | ... cache_read=0   (first call)

# Amazon Bedrock (work)
text, usage = cached_bedrock_call(
    system_prompt=LONG_STABLE_PROMPT,
    user_message="Summarize the Q3 contract.",
)
print(usage.summary())   # [bedrock] HIT | ... cache_read=... (2nd identical call within TTL)
```

Call the same function twice within the TTL to see `cache_read` go non-zero on the second call — that's the hit.

### Tool-definition caching (Bedrock, agentic workflows)

For agent loops that resend the same big tool catalogue every turn, caching the **tools** is often a bigger win than caching the system prompt. Tools render before system/messages, so a `cachePoint` at the end of the tools array caches the whole catalogue:

```python
from elkins_llm_promptcache.core import cached_bedrock_call_with_tools

response, usage = cached_bedrock_call_with_tools(
    system_prompt=LONG_STABLE_PROMPT,
    user_message="Find flights to Seattle next Tuesday.",
    tools=MY_TOOLS,          # list of {"toolSpec": {...}} — cachePoint appended for you
    cache_system=True,       # also cache the system prompt (2nd breakpoint)
)
print(usage.summary())
# response is the FULL Converse dict, so you can read tool_use blocks / stopReason
```

## Best practice (both providers)

- **Cache the static, not the dynamic**: system prompts, tool schemas, long docs. Keep the user turn after the breakpoint.
- **Order stable → dynamic** (tools → system → context → user query): any change before a breakpoint invalidates the whole cached prefix (byte-exact prefix match).
- **One breakpoint usually suffices** (~20-block lookback from the marker).
- **Mind the per-checkpoint minimum token thresholds**, or nothing caches (no error, just zeros):
  - Anthropic direct: Opus 5 practical floor ~512; treat 1024 as safe for other Opus/Sonnet; Haiku 2048.
  - Bedrock: Sonnet 4.5/4.6 ≥ 1024, Opus ≥ 4096.
- **Always inspect `CacheUsage`** to confirm hits and catch silent regressions.

- **A short answer is not the same as a finished one.** `max_tokens` is shared with the thinking
  blocks on a thinking-by-default model, so a call can spend the whole budget reasoning and
  return no text at all — billed in full, and indistinguishable from an empty answer in the
  returned string. Check `usage.truncated`.

## API

Calls:

- `cached_anthropic_call(*, system_prompt, user_message, model="claude-opus-5", max_tokens=1024, ttl=None, effort=None, client=None) -> (text, CacheUsage)`
- `cached_anthropic_call_with_tools(*, system_prompt, user_message, tools, model="claude-opus-5", max_tokens=1024, ttl=None, effort=None, cache_system=True, client=None) -> (response, CacheUsage)`
- `cached_bedrock_call(*, system_prompt, user_message, model_id=..., region="us-west-2", max_tokens=1024, ttl=None, client=None) -> (text, CacheUsage)`
- `cached_bedrock_call_with_tools(*, system_prompt, user_message, tools, model_id=..., region="us-west-2", max_tokens=1024, ttl=None, cache_system=True, client=None) -> (response_dict, CacheUsage)`

The two `*_with_tools` helpers are counterparts, not copies: the direct API puts `cache_control`
*inside* the last tool, Bedrock appends a separate `cachePoint` entry, and the tool schemas
themselves are snake_case on one and `toolSpec`-wrapped on the other. Tools do not port between
them.

Measurement (free, no tokens spent except where noted):

- `preflight_cache(*, system_prompt, model=..., provider="anthropic", region=..., client=None) -> Preflight` — will this prefix clear the model's minimum? `will_cache` is tri-state.
- `count_tokens_anthropic(*, system_prompt, user_message="", model=..., client=None) -> int`
- `count_tokens_bedrock(*, system_prompt, user_message="", model_id=..., region=..., client=None) -> int`
- `diagnose_anthropic_cache(*, system_prompt, user_message, model=..., max_tokens=1024, previous_message_id=None, client=None) -> (diagnostics, CacheUsage)` — the cache-diagnosis beta; first-party only, and this one does spend tokens.
- `CACHE_MINIMUMS` — the per-model minimum prefix as a checkable table.

Spend:

- `savings_from_usage(records, rates) -> Savings` — the counterfactual, from usage records; no credentials. `saved` can be negative, and that is the useful case.
- `bedrock_token_totals(*, start, end, region=..., model_ids=None, period=86400, client=None) -> [TokenTotals]` — account-level corroboration from CloudWatch.

`CacheUsage` — normalized fields: `input_tokens`, `output_tokens`, `cache_write_tokens`,
`cache_read_tokens`, `provider`, `raw` (the provider's usage record), `stop_reason`; plus
`.cache_hit`, `.truncated` and `.summary()`. `stop_reason` is passed through verbatim; both
providers spell output truncation `max_tokens`, which is what `.truncated` tests. `None` means
the provider reported no reason — not that the call ended cleanly.

## Development

```bash
uv sync --extra dev      # install pytest
uv run pytest            # run the mocked unit tests (no live API calls)
uv run python examples/demo_cache.py anthropic   # live write-then-hit demo
```

## Layout

```
elkins-llm-promptcache/
├── pyproject.toml
├── README.md
├── src/
│   └── elkins_llm_promptcache/
│       ├── __init__.py
│       ├── core.py
│       └── py.typed
├── tests/
│   └── test_core.py
└── examples/
    └── demo_cache.py
```
