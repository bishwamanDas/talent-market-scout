"""Adzuna tool: pagination, 429 retry, and timeout handling (httpx mock)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx

from talent_scout.tools import adzuna
from talent_scout.tools.adzuna import fetch_adzuna_postings

APP_ID = "fake-app-id"
APP_KEY = "fake-app-key"


def make_result(job_id):
    return {
        "id": job_id,
        "title": "Data Analyst",
        "company": {"display_name": "Acme"},
        "location": {"display_name": "Bangalore, Karnataka"},
        "description": "SQL, Excel and Python role.",
        "created": "2026-11-30T09:00:00Z",
        "salary_min": 700000,
        "salary_max": 1000000,
        "salary_currency": "INR",
        "salary_period": "annual",
        "redirect_url": f"https://example.com/jobs/{job_id}",
        "category": {"label": "Data Analyst"},
    }


def _postings_ids(postings):
    return [str(p.get("posting_id") or p.get("id")) for p in postings]


def test_pagination_follows_pages_until_target(monkeypatch):
    # Shrink the page size so the two-result first page is a *full* page and
    # the fetcher must request page 2 to reach the target of 3.
    monkeypatch.setattr(adzuna, "PAGE_SIZE", 2)
    pages_seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        # The Adzuna client puts the page number in the URL path
        # (.../jobs/{country}/search/{page}); fall back to a query param.
        if "page" in request.url.params:
            page = int(request.url.params["page"])
        else:
            page = int(request.url.path.rstrip("/").split("/")[-1])
        pages_seen.append(page)
        if page == 1:
            return httpx.Response(200, json={"results": [make_result(1), make_result(2)]})
        return httpx.Response(200, json={"results": [make_result(3)]})

    transport = httpx.MockTransport(handler)
    postings, warnings = fetch_adzuna_postings(
        "Data Analyst",
        "Bangalore",
        country_code="in",
        max_days_old=30,
        target_postings=3,
        app_id=APP_ID,
        app_key=APP_KEY,
        transport=transport,
    )

    assert len(postings) == 3
    assert _postings_ids(postings) == ["1", "2", "3"]
    assert pages_seen == [1, 2]
    assert isinstance(warnings, list)


def test_rate_limit_429_is_retried_then_succeeds():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, json={"error": "slow down"})
        return httpx.Response(200, json={"results": [make_result(9)]})

    transport = httpx.MockTransport(handler)
    postings, warnings = fetch_adzuna_postings(
        "Software Engineer",
        "Austin",
        country_code="us",
        max_days_old=30,
        target_postings=1,
        app_id=APP_ID,
        app_key=APP_KEY,
        transport=transport,
        timeout=5.0,
    )

    assert calls["count"] >= 2
    assert len(postings) == 1
    assert _postings_ids(postings) == ["9"]


def test_timeout_returns_empty_postings_with_warnings():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    transport = httpx.MockTransport(handler)
    postings, warnings = fetch_adzuna_postings(
        "Data Analyst",
        "Bangalore",
        country_code="in",
        max_days_old=30,
        target_postings=5,
        app_id=APP_ID,
        app_key=APP_KEY,
        transport=transport,
        timeout=5.0,
    )

    assert postings == []
    assert warnings  # non-empty: failure is reported, never raised
