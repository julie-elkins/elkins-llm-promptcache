"""What caching actually saved -- and what it cost when it did not work.

Two questions that look like one and are not:

    "What did we spend?"      -> billing. Reports what happened. Authoritative.
    "What did caching save?"  -> needs a COUNTERFACTUAL, which no billing API has.

Cost Explorer, CloudWatch and the first-party usage console all report actual spend.
None of them can tell you what the same workload would have cost with caching off,
because that run never happened. The counterfactual lives in exactly one place: the
per-call usage counters, which separate ordinary input tokens from cache writes and
cache reads. That is why this module computes savings from usage records and treats the
account-level numbers as corroboration rather than as the answer.

The arithmetic
--------------
A cache read is billed at a fraction of the input rate; a cache write is billed at a
PREMIUM over it. So the counterfactual is not "reads were free":

    actual    = (input + write*WRITE_MULT + read*READ_MULT) * input_rate + output*output_rate
    uncached  = (input + write          + read          ) * input_rate + output*output_rate
    saved     = uncached - actual

Read the consequence: a workload that writes a cache and never reads it back has
NEGATIVE savings. It paid the write premium for nothing. That is not an edge case to
guard against, it is the single most useful thing this module reports -- it is what a
silently non-caching prefix looks like once it reaches the bill, and it is invisible in
any view that only shows totals going up.

Prices
------
Rates are REQUIRED, never defaulted, and they carry a ``basis`` string saying where
they came from. Amazon Bedrock is partner-operated with its own pricing, so a Bedrock
cost checked against the first-party rate table is wrong in a way that looks fine. If
you cannot say where a number came from, this module will not let you quote a dollar
figure derived from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


__all__ = [
    "READ_MULTIPLIER",
    "WRITE_MULTIPLIER",
    "BEDROCK_TOKEN_METRICS",
    "Rates",
    "Savings",
    "TokenTotals",
    "bedrock_token_totals",
    "savings_from_usage",
]


# Multipliers on the INPUT rate. A read costs a tenth of an ordinary input token; a
# write costs a quarter more than one. Overridable per Rates because this structure is
# not universal -- some models publish a flat cache-read price instead of a multiple of
# their input rate, and pinning it here would quietly misprice them.
READ_MULTIPLIER = 0.10
WRITE_MULTIPLIER = 1.25


@dataclass(frozen=True)
class Rates:
    """Per-million-token prices, with a recorded basis.

    Attributes:
        input_per_mtok: Dollars per million ordinary input tokens.
        output_per_mtok: Dollars per million output tokens.
        basis: Where these numbers came from and when. Required, and required to be
            non-empty: a cost report whose prices have no provenance is the thing this
            field exists to prevent. Bedrock and the first-party API are separate
            pricing planes; say which one this is.

            Two things worth putting in the string, both verified against the AWS
            Pricing API on 2026-09-20. Bedrock prices per Region AND per service tier
            -- ``standard``, ``flex``, ``priority``, ``batch`` and their ``global-``
            variants are separate SKUs, and the spread between the cheapest and dearest
            tier for one model was over 3x, so a rate without a tier is ambiguous by
            more than the caching discount being measured. And the Pricing API's
            ``tokenType`` dimension does not carry Anthropic models at all: querying
            ``Cache Read Input Tokens`` in us-west-2 returns only third-party models, so
            a Claude-on-Bedrock rate has to be read off the pricing page by hand. There
            is no programmatic source to fall back on, which is why this field is a
            sentence rather than a URL.
        read_multiplier: Cache-read price as a multiple of the input rate.
        write_multiplier: Cache-write price as a multiple of the input rate.
    """

    input_per_mtok: float
    output_per_mtok: float
    basis: str
    read_multiplier: float = READ_MULTIPLIER
    write_multiplier: float = WRITE_MULTIPLIER

    def __post_init__(self) -> None:
        if not self.basis or not self.basis.strip():
            raise ValueError(
                "Rates.basis is required: record where these prices came from and when. "
                "Bedrock is partner-operated and priced separately from the first-party "
                "API, so an unsourced rate is how a Bedrock estimate silently inherits "
                "first-party numbers."
            )


@dataclass(frozen=True)
class Savings:
    """What caching did to a bill, derived from usage counters.

    Attributes:
        input_tokens: Ordinary (uncached, full-price) input tokens.
        output_tokens: Output tokens.
        cache_write_tokens: Tokens written to cache, billed at the write premium.
        cache_read_tokens: Tokens served from cache, billed at the read discount.
        calls: How many usage records were summed.
        actual_cost: What this workload cost, in dollars.
        uncached_cost: What it would have cost with no caching at all.
        rates: The Rates used, so the basis travels with the number.
    """

    input_tokens: int
    output_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    calls: int
    actual_cost: float
    uncached_cost: float
    rates: Rates

    @property
    def saved(self) -> float:
        """Dollars saved. NEGATIVE means caching cost more than it returned."""
        return self.uncached_cost - self.actual_cost

    @property
    def saved_pct(self) -> float | None:
        """Savings as a percentage of the uncached cost, or None if nothing was spent."""
        if self.uncached_cost == 0:
            return None
        return 100.0 * self.saved / self.uncached_cost

    @property
    def hit_rate(self) -> float | None:
        """Cache reads as a share of all input tokens, or None if there was no input.

        This is a token share, not a per-call rate: one call reading a large prefix
        moves it more than many calls that read nothing.
        """
        total_input = self.input_tokens + self.cache_write_tokens + self.cache_read_tokens
        if total_input == 0:
            return None
        return self.cache_read_tokens / total_input

    @property
    def reads_without_writes(self) -> bool:
        """True when tokens were read from cache but no write was ever billed.

        Physically impossible over a whole workload -- something had to write what was
        read -- so this means the write counter is not reaching these records, and every
        savings figure here is an UPPER bound by the unbilled write premium.

        Observed, not hypothetical: across 1,247 Sonnet 5 verdicts on Bedrock via
        ``AnthropicBedrock``, ``cache_read_input_tokens`` came back as 1219 on 1,152
        calls and 0 on the other 95, while ``cache_creation_input_tokens`` was 0 on all
        1,247. The 95 misses had to write the prefix. The field name is not the bug --
        its read counterpart populated correctly from the same usage object -- so on
        that path the write counter is simply absent, and an accounting that trusts it
        understates spend.

        Bound the error rather than ignoring it: unbilled writes are at most the tokens
        that were read but never accounted for, so the overstatement of ``saved`` is at
        most ``(write_multiplier - 1)`` times the input rate over those tokens. On the
        run above that is about $0.09 against $3.79 of claimed savings.
        """
        return self.cache_read_tokens > 0 and self.cache_write_tokens == 0

    @property
    def paid_for_nothing(self) -> bool:
        """True when cache writes were paid for and nothing was ever read back.

        The signature of a prefix under the model's minimum, a prefix being invalidated
        between calls, or a TTL expiring before the next call. Costs money and raises
        nothing -- see ``preflight_cache`` to catch the first of those before a run.
        """
        return self.cache_write_tokens > 0 and self.cache_read_tokens == 0

    def report(self) -> str:
        """A multi-line report. Leads with the warning when there is one."""
        lines: list[str] = []
        if self.paid_for_nothing:
            lines.append(
                "WARNING: cache writes were billed and nothing was read back. "
                "The write premium was paid for no return."
            )
        if self.reads_without_writes:
            lines.append(
                "WARNING: cache reads with zero billed writes. Something wrote what was "
                "read, so the write counter is missing from these records and the "
                "savings below are an UPPER bound."
            )
        pct = self.saved_pct
        hit = self.hit_rate
        lines += [
            f"calls                {self.calls:>14,}",
            f"input tokens         {self.input_tokens:>14,}  (full price)",
            f"cache write tokens   {self.cache_write_tokens:>14,}  "
            f"({self.rates.write_multiplier}x input)",
            f"cache read tokens    {self.cache_read_tokens:>14,}  "
            f"({self.rates.read_multiplier}x input)",
            f"output tokens        {self.output_tokens:>14,}",
            f"cache hit rate       {'n/a' if hit is None else format(hit, '>13.1%')}",
            "",
            f"actual cost          ${self.actual_cost:>13,.4f}",
            f"cost with no caching ${self.uncached_cost:>13,.4f}",
            f"saved                ${self.saved:>13,.4f}"
            + ("" if pct is None else f"  ({pct:.1f}%)"),
            "",
            f"price basis          {self.rates.basis}",
        ]
        return "\n".join(lines)


def savings_from_usage(records: Iterable[Any], rates: Rates) -> Savings:
    """Sum usage records and price the counterfactual against them.

    Args:
        records: Any iterable of objects carrying ``input_tokens``, ``output_tokens``,
            ``cache_write_tokens`` and ``cache_read_tokens``. ``CacheUsage`` satisfies
            this, and so does any dataclass or row that uses the same four names --
            including a verdict record read back out of a run transcript, which is the
            point: the arithmetic runs offline against what a run already wrote down,
            with no need to re-spend anything.
        rates: Prices, with a basis.

    Returns:
        A Savings.
    """
    totals = {"input_tokens": 0, "output_tokens": 0, "cache_write_tokens": 0,
              "cache_read_tokens": 0}
    calls = 0
    for record in records:
        calls += 1
        for name in totals:
            totals[name] += int(getattr(record, name, 0) or 0)

    in_rate = rates.input_per_mtok / 1_000_000
    out_rate = rates.output_per_mtok / 1_000_000

    billable_input = (
        totals["input_tokens"]
        + totals["cache_write_tokens"] * rates.write_multiplier
        + totals["cache_read_tokens"] * rates.read_multiplier
    )
    # The counterfactual: with caching off, every one of those tokens is an ordinary
    # input token. Note that this makes the write premium a LOSS, which is correct.
    plain_input = (
        totals["input_tokens"] + totals["cache_write_tokens"] + totals["cache_read_tokens"]
    )
    output_cost = totals["output_tokens"] * out_rate

    return Savings(
        input_tokens=totals["input_tokens"],
        output_tokens=totals["output_tokens"],
        cache_write_tokens=totals["cache_write_tokens"],
        cache_read_tokens=totals["cache_read_tokens"],
        calls=calls,
        actual_cost=billable_input * in_rate + output_cost,
        uncached_cost=plain_input * in_rate + output_cost,
        rates=rates,
    )


# ---------------------------------------------------------------------------
# Account-level corroboration: Amazon Bedrock via CloudWatch.
#
# These four metric names were read off `cloudwatch list-metrics --namespace
# AWS/Bedrock` rather than recalled, because a wrong metric name here does not error --
# GetMetricData returns an empty series for a name nobody publishes, which reads
# exactly like a workload that did not run.
# ---------------------------------------------------------------------------

BEDROCK_TOKEN_METRICS = {
    "input_tokens": "InputTokenCount",
    "output_tokens": "OutputTokenCount",
    "cache_read_tokens": "CacheReadInputTokenCount",
    "cache_write_tokens": "CacheWriteInputTokenCount",
    "calls": "Invocations",
}


@dataclass(frozen=True)
class TokenTotals:
    """Account-level token counts from CloudWatch, for one model or all models.

    Attributes:
        model_id: The ModelId dimension, or None for the un-dimensioned total.
        input_tokens / output_tokens / cache_write_tokens / cache_read_tokens / calls:
            Sums over the requested window.
        empty_series: Metric keys whose series came back with no datapoints at all.
            Read this before believing a zero: an unpublished metric name and a genuinely
            idle model are the same empty list, and only this field tells them apart.
    """

    model_id: str | None
    input_tokens: int
    output_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    calls: int
    empty_series: tuple[str, ...] = field(default=())

    def as_usage_like(self) -> Any:
        """Adapt to the shape ``savings_from_usage`` consumes, as a single summed record."""
        return self


def bedrock_token_totals(
    *,
    start,
    end,
    region: str = "us-west-2",
    model_ids: Sequence[str] | None = None,
    period: int = 86400,
    client: Any | None = None,
) -> list[TokenTotals]:
    """Sum Bedrock token metrics from CloudWatch, per model.

    This is corroboration, not the savings answer: it tells you what the account
    actually did, which is the right cross-check against what your own logs claim, and
    it cannot tell you what caching saved because it has no counterfactual.

    Caveat worth stating out loud: these are ACCOUNT-level metrics. Everything hitting
    Bedrock in the account and Region lands here, including coding agents and other
    people's work. Do not read a total as one workload's.

    Args:
        start: Window start (timezone-aware ``datetime``).
        end: Window end (timezone-aware ``datetime``).
        region: AWS Region.
        model_ids: Model ids to break out. None returns a single un-dimensioned total
            across all models -- which is the WRONG input for a dollar figure whenever
            more than one model ran, because they are priced differently.
        period: Aggregation period in seconds.
        client: A boto3 ``cloudwatch`` client, or None to construct one.

    Returns:
        One TokenTotals per requested model (or one un-dimensioned total).
    """
    if client is None:
        try:
            import boto3  # lazy import
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise RuntimeError(
                'boto3 not installed. Run: uv add "elkins-llm-promptcache[bedrock]"'
            ) from exc
        client = boto3.client("cloudwatch", region_name=region)

    targets: list[str | None] = list(model_ids) if model_ids else [None]
    queries: list[dict[str, Any]] = []
    index: dict[str, tuple[int, str]] = {}

    for t_i, model_id in enumerate(targets):
        for key, metric_name in BEDROCK_TOKEN_METRICS.items():
            qid = f"q{t_i}_{key}"
            index[qid] = (t_i, key)
            stat: dict[str, Any] = {
                "Metric": {"Namespace": "AWS/Bedrock", "MetricName": metric_name},
                "Period": period,
                "Stat": "Sum",
            }
            if model_id is not None:
                stat["Metric"]["Dimensions"] = [{"Name": "ModelId", "Value": model_id}]
            queries.append({"Id": qid, "MetricStat": stat})

    sums: list[dict[str, int]] = [{k: 0 for k in BEDROCK_TOKEN_METRICS} for _ in targets]
    empties: list[set[str]] = [set() for _ in targets]

    # GetMetricData caps queries per call; chunk rather than assume the list fits.
    for chunk_start in range(0, len(queries), 500):
        chunk = queries[chunk_start:chunk_start + 500]
        token: str | None = None
        while True:
            params: dict[str, Any] = {
                "StartTime": start,
                "EndTime": end,
                "MetricDataQueries": chunk,
            }
            if token:
                params["NextToken"] = token
            response = client.get_metric_data(**params)
            for result in response.get("MetricDataResults", []):
                t_i, key = index[result["Id"]]
                values = result.get("Values", [])
                if not values:
                    empties[t_i].add(key)
                else:
                    empties[t_i].discard(key)
                    sums[t_i][key] += int(sum(values))
            token = response.get("NextToken")
            if not token:
                break

    return [
        TokenTotals(
            model_id=model_id,
            input_tokens=sums[t_i]["input_tokens"],
            output_tokens=sums[t_i]["output_tokens"],
            cache_write_tokens=sums[t_i]["cache_write_tokens"],
            cache_read_tokens=sums[t_i]["cache_read_tokens"],
            calls=sums[t_i]["calls"],
            empty_series=tuple(sorted(empties[t_i])),
        )
        for t_i, model_id in enumerate(targets)
    ]
