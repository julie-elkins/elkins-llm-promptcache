"""Unit tests for elkins_llm_promptcache.spend.

No credentials and no network: the CloudWatch tests drive a fake client, and the
savings arithmetic never had a network path to begin with -- which is the point of
computing the counterfactual from usage records rather than from a billing API.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from elkins_llm_promptcache.spend import (
    BEDROCK_TOKEN_METRICS,
    Rates,
    Savings,
    TokenTotals,
    bedrock_token_totals,
    savings_from_usage,
)


# A deliberately round rate table so the expected dollar figures below can be checked
# by hand. $3/MTok in, $15/MTok out. The basis says what it is, which is the whole
# discipline this dataclass exists to enforce.
RATES = Rates(
    input_per_mtok=3.0,
    output_per_mtok=15.0,
    basis="synthetic round numbers for unit tests -- not any real price list",
)


@dataclass
class Rec:
    """A usage record, structurally typed: four attribute names is the whole contract."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


# --------------------------------------------------------------------------- #
# Rates
# --------------------------------------------------------------------------- #

def test_rates_requires_a_basis():
    with pytest.raises(ValueError, match="basis"):
        Rates(input_per_mtok=3.0, output_per_mtok=15.0, basis="")


def test_rates_rejects_a_whitespace_basis():
    """A space is not a provenance. Otherwise the check is trivially defeated."""
    with pytest.raises(ValueError, match="basis"):
        Rates(input_per_mtok=3.0, output_per_mtok=15.0, basis="   ")


def test_rates_error_names_the_bedrock_confusion_it_prevents():
    with pytest.raises(ValueError, match="partner-operated"):
        Rates(input_per_mtok=3.0, output_per_mtok=15.0, basis="")


# --------------------------------------------------------------------------- #
# savings_from_usage: the arithmetic
# --------------------------------------------------------------------------- #

def test_no_caching_at_all_saves_exactly_nothing():
    """With no cache tokens either way, actual and counterfactual must be identical --
    not merely close. A savings figure that drifts on an uncached workload would make
    every other number in the report unfalsifiable."""
    s = savings_from_usage([Rec(input_tokens=1_000_000, output_tokens=100_000)], RATES)
    assert s.actual_cost == s.uncached_cost
    assert s.saved == 0.0
    assert s.saved_pct == 0.0
    assert s.hit_rate == 0.0


def test_a_pure_read_saves_ninety_percent_of_the_input_cost():
    # 1M tokens read from cache at 0.10x $3 = $0.30, against $3.00 uncached.
    s = savings_from_usage([Rec(cache_read_tokens=1_000_000)], RATES)
    assert s.actual_cost == pytest.approx(0.30)
    assert s.uncached_cost == pytest.approx(3.00)
    assert s.saved == pytest.approx(2.70)
    assert s.saved_pct == pytest.approx(90.0)


def test_a_write_with_no_read_is_a_LOSS_not_a_saving():
    """The whole reason this module exists. A cache that was written and never read
    cost 1.25x what not caching would have, and every dashboard that only totals spend
    shows this as ordinary usage."""
    s = savings_from_usage([Rec(cache_write_tokens=1_000_000)], RATES)
    assert s.actual_cost == pytest.approx(3.75)
    assert s.uncached_cost == pytest.approx(3.00)
    assert s.saved == pytest.approx(-0.75)
    assert s.saved < 0
    assert s.paid_for_nothing is True
    assert "WARNING" in s.report()


def test_one_write_amortised_over_many_reads_turns_positive():
    """Write once, read nine times: the premium is paid back and then some."""
    records = [Rec(cache_write_tokens=100_000)] + [Rec(cache_read_tokens=100_000)] * 9
    s = savings_from_usage(records, RATES)
    assert s.calls == 10
    assert s.saved > 0
    assert s.paid_for_nothing is False


def test_the_break_even_point_is_between_one_and_two_reads():
    """A write costs +0.25 of an input token; each read saves 0.90. So a single read
    already repays the premium -- and zero reads never do. Pinning this stops the
    multipliers being 'tidied' into something that quietly moves the break-even."""
    one_write = [Rec(cache_write_tokens=1000)]
    assert savings_from_usage(one_write, RATES).saved < 0
    assert savings_from_usage(one_write + [Rec(cache_read_tokens=1000)], RATES).saved > 0


def test_output_tokens_are_untouched_by_caching():
    """Caching prices input only. If output leaked into the counterfactual, savings
    would scale with response length, which would be wrong and flattering."""
    quiet = savings_from_usage([Rec(cache_read_tokens=100_000, output_tokens=0)], RATES)
    chatty = savings_from_usage(
        [Rec(cache_read_tokens=100_000, output_tokens=500_000)], RATES
    )
    assert quiet.saved == pytest.approx(chatty.saved)


def test_reads_with_no_billed_writes_is_flagged_as_an_upper_bound():
    """Observed on a real Bedrock run: 1.4M read tokens, zero billed writes across 1,247
    calls. Something wrote what was read, so the counter is missing and the savings are
    an upper bound. Silently reporting the figure would flatter every such workload."""
    s = savings_from_usage([Rec(cache_read_tokens=1_404_288)], RATES)
    assert s.reads_without_writes is True
    assert "UPPER bound" in s.report()


def test_reads_with_writes_present_is_not_flagged():
    s = savings_from_usage(
        [Rec(cache_write_tokens=1219, cache_read_tokens=1219)], RATES
    )
    assert s.reads_without_writes is False
    assert "UPPER bound" not in s.report()


def test_an_entirely_uncached_workload_is_not_flagged_for_missing_writes():
    """Zero reads and zero writes is consistent -- nothing cached. Only reads without
    writes are contradictory."""
    s = savings_from_usage([Rec(input_tokens=1_770_154)], RATES)
    assert s.reads_without_writes is False


def test_the_two_warnings_are_mutually_exclusive_by_construction():
    """paid_for_nothing needs writes and no reads; reads_without_writes is the mirror.
    A report should never carry both, which would be incoherent advice."""
    write_only = savings_from_usage([Rec(cache_write_tokens=1000)], RATES)
    read_only = savings_from_usage([Rec(cache_read_tokens=1000)], RATES)
    for s in (write_only, read_only):
        assert not (s.paid_for_nothing and s.reads_without_writes)


def test_paid_for_nothing_is_false_when_there_were_no_writes_either():
    """An entirely uncached workload is not a wasted cache -- it is no cache."""
    s = savings_from_usage([Rec(input_tokens=100)], RATES)
    assert s.paid_for_nothing is False


def test_empty_input_yields_zeros_and_None_ratios_rather_than_dividing_by_zero():
    s = savings_from_usage([], RATES)
    assert s.calls == 0
    assert s.actual_cost == 0.0
    # None, not 0.0: "no data" and "0% saved" are different claims.
    assert s.saved_pct is None
    assert s.hit_rate is None
    assert "n/a" in s.report()


def test_records_missing_a_field_are_read_as_zero_not_as_an_error():
    """A verdict row from an older run predates the cache counters. Treating its
    absent fields as zero is right; raising would make the historical transcripts
    unreadable, which is where the only counterfactual data lives."""

    class Partial:
        input_tokens = 500
        output_tokens = 100

    s = savings_from_usage([Partial()], RATES)
    assert s.input_tokens == 500
    assert s.cache_read_tokens == 0


def test_None_counters_are_read_as_zero():
    """Providers omit rather than zero these fields, so a deserialised record can
    carry None. int(None) would raise."""
    s = savings_from_usage([Rec(input_tokens=None, cache_read_tokens=1000)], RATES)  # type: ignore[arg-type]
    assert s.input_tokens == 0
    assert s.cache_read_tokens == 1000


def test_hit_rate_is_a_share_of_all_input_tokens():
    s = savings_from_usage(
        [Rec(input_tokens=250, cache_write_tokens=250, cache_read_tokens=500)], RATES
    )
    assert s.hit_rate == pytest.approx(0.5)


def test_the_price_basis_travels_into_the_report():
    """A dollar figure quoted without its basis is the failure this carries."""
    s = savings_from_usage([Rec(cache_read_tokens=1000)], RATES)
    assert RATES.basis in s.report()


def test_custom_multipliers_are_honoured():
    """Some models publish a flat cache-read price rather than a multiple of input,
    so the multipliers must not be baked in."""
    flat = Rates(
        input_per_mtok=3.0,
        output_per_mtok=15.0,
        basis="hypothetical flat-read model",
        read_multiplier=0.5,
    )
    s = savings_from_usage([Rec(cache_read_tokens=1_000_000)], flat)
    assert s.actual_cost == pytest.approx(1.50)
    assert s.saved == pytest.approx(1.50)


def test_a_cache_usage_object_is_accepted_directly():
    """The point of structural typing here: CacheUsage already has the four names."""
    from elkins_llm_promptcache import CacheUsage

    u = CacheUsage(100, 20, 0, 4096, "bedrock", raw=None)
    s = savings_from_usage([u], RATES)
    assert s.cache_read_tokens == 4096
    assert s.saved > 0


# --------------------------------------------------------------------------- #
# bedrock_token_totals
# --------------------------------------------------------------------------- #

class FakeCloudWatch:
    """Mimics boto3 cloudwatch.get_metric_data.

    Values are keyed by (model_id, metric_name); anything unlisted comes back with an
    empty Values list, which is exactly how CloudWatch answers for a metric nobody
    publishes -- and is the behaviour ``empty_series`` exists to make visible.
    """

    def __init__(self, values: dict[tuple[str | None, str], list[float]],
                 pages: int = 1):
        self._values = values
        self._pages = pages
        self.calls: list[dict[str, Any]] = []

    def get_metric_data(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        results = []
        for query in kwargs["MetricDataQueries"]:
            metric = query["MetricStat"]["Metric"]
            dims = metric.get("Dimensions") or []
            model = dims[0]["Value"] if dims else None
            key = (model, metric["MetricName"])
            results.append({"Id": query["Id"], "Values": list(self._values.get(key, []))})
        page = len(self.calls)
        out: dict[str, Any] = {"MetricDataResults": results}
        if page < self._pages:
            out["NextToken"] = f"page{page}"
        return out


WINDOW = {
    "start": datetime(2026, 9, 10, tzinfo=timezone.utc),
    "end": datetime(2026, 9, 20, tzinfo=timezone.utc),
}


def test_metric_names_are_the_ones_bedrock_actually_publishes():
    """Read off `list-metrics --namespace AWS/Bedrock`. A wrong name here does not
    error -- it returns an empty series, indistinguishable from an idle model."""
    assert BEDROCK_TOKEN_METRICS["cache_read_tokens"] == "CacheReadInputTokenCount"
    assert BEDROCK_TOKEN_METRICS["cache_write_tokens"] == "CacheWriteInputTokenCount"
    assert BEDROCK_TOKEN_METRICS["input_tokens"] == "InputTokenCount"
    assert BEDROCK_TOKEN_METRICS["output_tokens"] == "OutputTokenCount"
    assert BEDROCK_TOKEN_METRICS["calls"] == "Invocations"


def test_totals_sum_datapoints_per_model():
    client = FakeCloudWatch({
        ("m1", "InputTokenCount"): [100.0, 200.0],
        ("m1", "CacheReadInputTokenCount"): [1000.0, 2000.0],
        ("m1", "Invocations"): [5.0, 5.0],
    })
    [totals] = bedrock_token_totals(model_ids=["m1"], client=client, **WINDOW)
    assert totals.model_id == "m1"
    assert totals.input_tokens == 300
    assert totals.cache_read_tokens == 3000
    assert totals.calls == 10


def test_a_metric_with_no_datapoints_is_recorded_in_empty_series():
    """So a zero can be told apart from a metric that was never published. Without
    this the two are the same integer."""
    client = FakeCloudWatch({("m1", "InputTokenCount"): [100.0]})
    [totals] = bedrock_token_totals(model_ids=["m1"], client=client, **WINDOW)
    assert totals.cache_read_tokens == 0
    assert "cache_read_tokens" in totals.empty_series
    assert "input_tokens" not in totals.empty_series


def test_each_model_gets_its_own_dimensioned_queries():
    client = FakeCloudWatch({
        ("a", "InputTokenCount"): [10.0],
        ("b", "InputTokenCount"): [20.0],
    })
    results = bedrock_token_totals(model_ids=["a", "b"], client=client, **WINDOW)
    assert [r.model_id for r in results] == ["a", "b"]
    assert [r.input_tokens for r in results] == [10, 20]
    sent = client.calls[0]["MetricDataQueries"]
    assert len(sent) == 2 * len(BEDROCK_TOKEN_METRICS)


def test_omitting_model_ids_queries_undimensioned():
    client = FakeCloudWatch({(None, "InputTokenCount"): [42.0]})
    [totals] = bedrock_token_totals(client=client, **WINDOW)
    assert totals.model_id is None
    assert totals.input_tokens == 42
    assert "Dimensions" not in client.calls[0]["MetricDataQueries"][0]["MetricStat"]["Metric"]


def test_pagination_is_followed_and_not_double_counted():
    """GetMetricData paginates. Dropping page 2 understates the total silently; the
    fake returns the same values on both pages, so a sum of 200 proves both pages were
    read and 100 proves one was dropped."""
    client = FakeCloudWatch({("m1", "InputTokenCount"): [100.0]}, pages=2)
    [totals] = bedrock_token_totals(model_ids=["m1"], client=client, **WINDOW)
    assert len(client.calls) == 2
    assert client.calls[1]["NextToken"] == "page1"
    assert totals.input_tokens == 200


def test_the_window_is_passed_through_untouched():
    client = FakeCloudWatch({})
    bedrock_token_totals(model_ids=["m1"], client=client, **WINDOW)
    assert client.calls[0]["StartTime"] == WINDOW["start"]
    assert client.calls[0]["EndTime"] == WINDOW["end"]


def test_period_is_forwarded_to_every_query():
    client = FakeCloudWatch({})
    bedrock_token_totals(model_ids=["m1"], period=3600, client=client, **WINDOW)
    assert all(q["MetricStat"]["Period"] == 3600
               for q in client.calls[0]["MetricDataQueries"])


def test_stat_is_sum_because_these_are_counters():
    """Average over a token counter answers a question nobody asked."""
    client = FakeCloudWatch({})
    bedrock_token_totals(model_ids=["m1"], client=client, **WINDOW)
    assert all(q["MetricStat"]["Stat"] == "Sum"
               for q in client.calls[0]["MetricDataQueries"])


def test_totals_feed_the_savings_calculator():
    """The two halves join: account-level counters priced with an explicit basis.
    Still per-model, because models are priced differently."""
    client = FakeCloudWatch({
        ("m1", "InputTokenCount"): [1_000_000.0],
        ("m1", "CacheReadInputTokenCount"): [1_000_000.0],
    })
    [totals] = bedrock_token_totals(model_ids=["m1"], client=client, **WINDOW)
    s = savings_from_usage([totals], RATES)
    assert s.calls == 1  # one summed record, NOT the invocation count
    assert s.cache_read_tokens == 1_000_000
    assert s.saved == pytest.approx(2.70)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
