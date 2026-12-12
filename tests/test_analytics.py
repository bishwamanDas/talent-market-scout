"""Deterministic analytics: canonical skills, compensation, FX, recency."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from talent_scout.analytics import (
    aggregate_metrics,
    annualize,
    canonical_skill,
    convert_amount,
    extract_skills_from_text,
    salary_midpoint_annual,
)
from talent_scout.config import FX_RATES_TO_USD
from talent_scout.schemas import BatchExtraction


def make_posting(posting_id, salary_min=None, salary_max=None, currency="USD",
                 period="annual", created="2026-11-30T09:00:00Z",
                 title="Data Analyst", description="", company="Acme",
                 location="Bangalore"):
    posting = {
        "posting_id": posting_id,
        "id": posting_id,
        "title": title,
        "company": company,
        "location": location,
        "description": description,
        "created": created,
        "salary_currency": currency,
        "currency": currency,
        "salary_period": period,
        "period": period,
        "category": "Data",
    }
    if salary_min is not None:
        posting["salary_min"] = salary_min
    if salary_max is not None:
        posting["salary_max"] = salary_max
    return posting


def make_extraction(posting_id, skills, is_relevant=True):
    return BatchExtraction(
        posting_id=str(posting_id),
        is_relevant=is_relevant,
        canonical_skills=list(skills),
        normalized_title="",
    )


def _rate(code):
    return FX_RATES_TO_USD.get(code) or FX_RATES_TO_USD.get(code.lower())


def _top_skill(metrics, needle):
    for entry in metrics["top_skills"]:
        if needle.lower() in str(entry["skill"]).lower():
            return entry
    return None


def test_canonical_skill_merges_postgres_variants():
    assert canonical_skill("Postgres") == canonical_skill("PostgreSQL")
    assert canonical_skill("  postgres  ").lower() == "postgresql"
    assert canonical_skill("React.js") == canonical_skill("React")


def test_extract_skills_from_text_finds_variants_once():
    skills = extract_skills_from_text(
        "We use PostgreSQL (Postgres), JavaScript with React.js, and plain JS tooling."
    )
    lowered = [s.lower() for s in skills]
    assert "postgresql" in lowered
    assert lowered.count("postgresql") == 1
    assert "javascript" in lowered
    assert "react" in lowered


def test_aggregate_counts_canonical_skill_once_per_posting():
    # Both spellings on posting 1 must still count PostgreSQL only once for it.
    postings = [
        make_posting("p1", title="Backend Engineer"),
        make_posting("p2", title="Backend Engineer"),
        make_posting("p3", title="Backend Engineer"),
    ]
    extractions = [
        make_extraction("p1", ["PostgreSQL", "Postgres", "Python"]),
        make_extraction("p2", ["PostgreSQL"]),
        make_extraction("p3", ["Postgres", "PostgreSQL", "python"]),
    ]
    metrics = aggregate_metrics(postings, extractions, target_currency="USD")

    postgres = _top_skill(metrics, "postgres")
    assert postgres is not None
    assert postgres["count"] == 3  # once per posting, not 5 raw mentions
    python_skill = _top_skill(metrics, "python")
    assert python_skill is not None
    assert python_skill["count"] == 2
    assert metrics["relevant_count"] == 3


def test_compensation_median_and_quartiles_on_known_set():
    # Hand-computed for sorted salaries (linear interpolation):
    # [40k, 50k, 50k, 60k, 70k, 80k, 80k, 90k, 100k], n=9
    # median = 70k (5th value), p25 = 3rd value = 50k, p75 = 7th value = 80k.
    salaries = [40000, 50000, 50000, 60000, 70000, 80000, 80000, 90000, 100000]
    postings = [
        make_posting(f"s{i}", salary_min=value, salary_max=value)
        for i, value in enumerate(salaries)
    ]
    extractions = [make_extraction(p["posting_id"], []) for p in postings]
    metrics = aggregate_metrics(postings, extractions, target_currency="USD")
    comp = metrics["compensation"]

    assert comp is not None
    assert comp["count"] == 9
    assert comp["min"] == 40000
    assert comp["max"] == 100000
    assert comp["p25"] == 50000
    assert comp["median"] == 70000
    assert comp["p75"] == 80000
    assert comp["currency"] == "USD"
    assert comp["period"] == "annual"
    assert metrics["disclosed_count"] == 9
    assert metrics["pay_disclosure_pct"] == 100.0


def test_hourly_salary_annualizes_to_104000():
    # 50 USD/hour * 2080 hours = 104000 USD/year.
    posting = make_posting("h1", salary_min=50, salary_max=50, period="hourly")
    assert annualize(50, "hourly") == 104000
    assert salary_midpoint_annual(posting, "USD") == 104000

    metrics = aggregate_metrics(
        [posting], [make_extraction("h1", [])], target_currency="USD"
    )
    assert metrics["compensation"] is not None
    assert metrics["compensation"]["median"] == 104000
    assert metrics["compensation"]["currency"] == "USD"


def test_currency_conversion_gbp_to_usd_uses_fx_rates():
    rate_gbp = _rate("GBP")
    rate_usd = _rate("USD")
    assert rate_gbp and rate_usd
    expected = 1000 * rate_gbp / rate_usd

    assert convert_amount(1000, "GBP", "USD") == pytest.approx(expected)

    posting = make_posting("g1", salary_min=1000, salary_max=1000, currency="GBP")
    assert salary_midpoint_annual(posting, "USD") == pytest.approx(expected)

    metrics = aggregate_metrics(
        [posting], [make_extraction("g1", [])], target_currency="USD"
    )
    assert metrics["compensation"]["median"] == pytest.approx(expected)
    assert metrics["compensation"]["currency"] == "USD"


def test_zero_salary_postings_give_no_compensation():
    postings = [make_posting("z1"), make_posting("z2")]
    extractions = [make_extraction("z1", ["SQL"]), make_extraction("z2", ["SQL"])]
    metrics = aggregate_metrics(postings, extractions, target_currency="USD")

    assert metrics["compensation"] is None
    assert metrics["disclosed_count"] == 0
    assert metrics["pay_disclosure_pct"] == 0
    assert metrics["relevant_count"] == 2


def test_recency_is_relative_to_newest_posting():
    # Ages vs newest (2026-11-30): 0d, 6d -> last 7; 20d -> last 30; 60d -> older.
    postings = [
        make_posting("r1", created="2026-11-30T09:00:00Z"),
        make_posting("r2", created="2026-11-24T09:00:00Z"),
        make_posting("r3", created="2026-11-10T09:00:00Z"),
        make_posting("r4", created="2026-10-01T09:00:00Z"),
    ]
    extractions = [make_extraction(p["posting_id"], []) for p in postings]
    metrics = aggregate_metrics(postings, extractions, target_currency="USD")
    assert metrics["recency"] == {
        "last_7_days": 2,
        "last_14_days": 0,
        "last_30_days": 1,
        "older_or_unknown": 1,
    }


def test_percentages_are_rounded_to_one_decimal_place():
    # 1 of 7 disclosed (14.2857... -> 14.3), 3 of 7 with SQL (42.8571... -> 42.9).
    postings = [
        make_posting(
            f"p{i}",
            salary_min=80000 if i == 0 else None,
            salary_max=90000 if i == 0 else None,
        )
        for i in range(7)
    ]
    extractions = [
        make_extraction(f"p{i}", ["SQL"] if i < 3 else ["Python"])
        for i in range(7)
    ]
    metrics = aggregate_metrics(postings, extractions, target_currency="USD")

    assert metrics["pay_disclosure_pct"] == 14.3
    assert metrics["compensation"]["pay_disclosure_pct"] == 14.3
    sql = _top_skill(metrics, "sql")
    python_skill = _top_skill(metrics, "python")
    assert sql is not None and sql["pct"] == 42.9
    assert python_skill is not None and python_skill["pct"] == 57.1
