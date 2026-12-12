"""Adzuna jobs API client and LangChain tool.

Never raises: failures surface as warnings so the agent can report them
instead of crashing a run.
"""

import json
import time

import httpx
from langchain_core.tools import tool

from talent_scout.config import COUNTRY_CURRENCIES, MAX_PAGES, PAGE_SIZE, get_settings

# Cities before countries: a generic hint such as "uk" must not win over a
# city, and "australia" must not be misread by shorter generic substrings.
_CITY_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("in", ("bangalore", "delhi", "mumbai", "hyderabad", "pune")),
    ("us", ("texas", "austin", "california", "new york", "seattle", "chicago", "boston")),
    ("gb", ("london", "manchester")),
    ("ca", ("toronto", "vancouver")),
    ("au", ("sydney", "melbourne")),
    ("sg", ("singapore",)),
    ("de", ("berlin", "munich")),
    ("fr", ("paris",)),
    ("jp", ("tokyo",)),
    ("ae", ("dubai",)),
)
_COUNTRY_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("in", ("india",)),
    ("au", ("australia",)),
    ("ca", ("canada",)),
    ("de", ("germany",)),
    ("fr", ("france",)),
    ("jp", ("japan",)),
    ("ae", ("uae",)),
    ("gb", ("united kingdom", "england", "uk")),
    ("us", ("united states", "usa")),
)

_MISSING_CREDS = "Adzuna credentials missing: set ADZUNA_APP_ID/ADZUNA_APP_KEY in .env"


def infer_country_code(location: str) -> str:
    if not location:
        return "us"
    text = location.lower()
    for code, hints in _CITY_HINTS + _COUNTRY_HINTS:
        if any(hint in text for hint in hints):
            return code
    return "us"


def _normalize_result(raw: dict, default_currency: str | None = None) -> dict:
    def _display_name(value: object) -> str:
        # Adzuna nests {"display_name": ...}; tolerate a flat string too.
        if isinstance(value, dict):
            return value.get("display_name") or ""
        return value if isinstance(value, str) else ""

    def _to_float(value: object) -> float | None:
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    category = raw.get("category")
    if isinstance(category, dict):
        category_label = category.get("label") or category.get("tag") or ""
    elif isinstance(category, str):
        category_label = category
    else:
        category_label = ""

    return {
        "posting_id": raw.get("id") or raw.get("posting_id") or "",
        "title": raw.get("title") or "",
        "company": _display_name(raw.get("company")),
        "location": _display_name(raw.get("location")),
        "description": raw.get("description") or "",
        "salary_min": _to_float(raw.get("salary_min")),
        "salary_max": _to_float(raw.get("salary_max")),
        "salary_currency": raw.get("salary_currency") or raw.get("salaryCurrency") or default_currency,
        "salary_period": raw.get("salary_period") or raw.get("salaryPeriod"),
        "created": raw.get("created") or "",
        "redirect_url": raw.get("redirect_url") or "",
        "category": category_label,
    }


def _fetch_page(
    country_code,
    what,
    where,
    page,
    max_days_old,
    results_per_page=50,
    app_id=None,
    app_key=None,
    transport=None,
    timeout=15.0,
) -> tuple[list[dict], list[str]]:
    url = f"https://api.adzuna.com/v1/api/jobs/{country_code}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": results_per_page,
    }
    warnings: list[str] = []
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            for attempt in range(3):
                try:
                    response = client.get(url, params=params)
                except (httpx.TimeoutException, httpx.RequestError) as exc:
                    message = f"Adzuna request failed (page {page}, attempt {attempt + 1}/3): {exc}"
                    if attempt < 2:
                        warnings.append(message)
                        time.sleep(0.5 * 2**attempt)
                        continue
                    return [], warnings + [message]

                status = response.status_code
                if status == 200:
                    try:
                        payload = response.json()
                    except Exception as exc:  # malformed body: do not retry a bad payload
                        return [], warnings + [f"Adzuna response parse failed (page {page}): {exc}"]
                    results = payload.get("results", []) if isinstance(payload, dict) else []
                    if not isinstance(results, list):
                        results = []
                    default_currency = COUNTRY_CURRENCIES.get((country_code or "").strip().lower())
                    return [
                        _normalize_result(r, default_currency=default_currency)
                        for r in results
                        if isinstance(r, dict)
                    ], warnings

                message = f"Adzuna request failed (page {page}, attempt {attempt + 1}/3): HTTP {status}"
                if (status == 429 or 500 <= status < 600) and attempt < 2:
                    warnings.append(message)
                    time.sleep(0.5 * 2**attempt)
                    continue
                return [], warnings + [message]
    except Exception as exc:  # never raise to the agent
        return [], warnings + [f"Adzuna request failed (page {page}): {exc}"]
    return [], warnings + [f"Adzuna request failed (page {page}): exhausted retries"]


def fetch_adzuna_postings(
    what,
    where,
    country_code="us",
    max_days_old=30,
    target_postings=50,
    app_id=None,
    app_key=None,
    transport=None,
    timeout=15.0,
) -> tuple[list[dict], list[str]]:
    if app_id is None or app_key is None:
        try:
            settings = get_settings()
        except Exception:  # unreadable settings == missing credentials, not a crash
            settings = None
        if app_id is None:
            app_id = getattr(settings, "adzuna_app_id", None)
        if app_key is None:
            app_key = getattr(settings, "adzuna_app_key", None)
    if not app_id or not app_key:
        return [], [_MISSING_CREDS]
    if target_postings is not None and target_postings <= 0:
        return [], []

    collected: list[dict] = []
    warnings: list[str] = []
    for page in range(1, MAX_PAGES + 1):
        batch, page_warnings = _fetch_page(
            country_code,
            what,
            where,
            page,
            max_days_old,
            results_per_page=PAGE_SIZE,
            app_id=app_id,
            app_key=app_key,
            transport=transport,
            timeout=timeout,
        )
        warnings.extend(page_warnings)
        if not batch:
            break
        collected.extend(batch)
        if len(collected) >= target_postings:
            break
        if len(batch) < PAGE_SIZE:  # short page is the last page
            break
    return collected[:target_postings], warnings


@tool
def search_jobs_adzuna(
    what: str,
    where: str,
    country_code: str = "us",
    max_days_old: int = 30,
    target_postings: int = 50,
    page: int = 1,
    results_per_page: int = 50,
) -> str:
    """Search live job postings on Adzuna. Returns a JSON string with postings, warnings, and error."""
    try:
        settings = get_settings()
        app_id = getattr(settings, "adzuna_app_id", None)
        app_key = getattr(settings, "adzuna_app_key", None)
        if not app_id or not app_key:
            return json.dumps({"postings": [], "warnings": [_MISSING_CREDS], "error": _MISSING_CREDS})

        per_page = results_per_page or PAGE_SIZE
        if target_postings is not None and target_postings > per_page:
            # Multi-page: keep paging from the requested page until the
            # target is met or Adzuna returns a short/empty page.
            postings, warnings = [], []
            current_page = page
            while len(postings) < target_postings and current_page - page < MAX_PAGES:
                batch, page_warnings = _fetch_page(
                    country_code,
                    what,
                    where,
                    current_page,
                    max_days_old,
                    results_per_page=per_page,
                    app_id=app_id,
                    app_key=app_key,
                )
                warnings.extend(page_warnings)
                if not batch:
                    break
                postings.extend(batch)
                current_page += 1
                if len(batch) < per_page:
                    break
            postings = postings[:target_postings]
        else:
            postings, warnings = _fetch_page(
                country_code,
                what,
                where,
                page,
                max_days_old,
                results_per_page=results_per_page,
                app_id=app_id,
                app_key=app_key,
            )
            if target_postings is not None and target_postings >= 0:
                postings = postings[:target_postings]
        error = warnings[-1] if not postings and warnings else None
        return json.dumps({"postings": postings, "warnings": warnings, "error": error})
    except Exception as exc:  # tool contract: always a JSON string, never an exception
        message = str(exc) or exc.__class__.__name__
        return json.dumps({"postings": [], "warnings": [message], "error": message})
