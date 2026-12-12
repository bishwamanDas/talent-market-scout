"""Deterministic analytics over job postings: no LLM, no wall-clock.

Recency is measured against the newest posting date in the set itself,
so results are reproducible for a given input.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from datetime import date, datetime, timezone
from typing import Any, Iterable, Mapping

try:  # keep analytics importable on stdlib alone; fall back to copies of the constants
    from .config import CONFIDENCE_THRESHOLDS, FX_RATES_TO_USD
except Exception:  # pragma: no cover - only when pydantic-settings is absent
    CONFIDENCE_THRESHOLDS = {  # type: ignore[assignment]
        "high_postings": 30,
        "medium_postings": 10,
        "high_pay": 15,
        "medium_pay": 5,
    }
    FX_RATES_TO_USD = {  # type: ignore[assignment]
        "USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012, "CAD": 0.72,
        "AUD": 0.66, "SGD": 0.74, "JPY": 0.0066, "AED": 0.27,
    }

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "react.js": "React",
    "reactjs": "React",
    "react": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "node": "Node.js",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "machine-learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "power-bi": "Power BI",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "aws": "AWS",
    "amazon web services": "AWS",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "mysql": "MySQL",
    "sql server": "SQL Server",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "redis": "Redis",
    "snowflake": "Snowflake",
    "kafka": "Kafka",
    "apache kafka": "Kafka",
    "spark": "Spark",
    "apache spark": "Spark",
    "azure": "Azure",
    "gcp": "GCP",
    "python": "Python",
    "sql": "SQL",
    "java": "Java",
    "typescript": "TypeScript",
    "golang": "Go",
    "go": "Go",
    "c#": "C#",
    "csharp": "C#",
    ".net": ".NET",
    "dotnet": ".NET",
    "spring": "Spring",
    "spring boot": "Spring Boot",
    "docker": "Docker",
    "git": "Git",
    "agile": "Agile",
    "scrum": "Scrum",
    "stakeholder": "Stakeholder",
    "stakeholders": "Stakeholder",
    "pandas": "pandas",
    "numpy": "NumPy",
    "tableau": "Tableau",
    "graphql": "GraphQL",
    "html": "HTML",
    "css": "CSS",
    "ci/cd": "CI/CD",
}

# (canonical skill, regex pattern) scanned case-insensitively, whole-phrase.
_SKILL_PATTERNS: list[tuple[str, str]] = [
    ("Python", r"python"),
    ("SQL", r"sql"),
    ("PostgreSQL", r"postgresql|postgres"),
    ("JavaScript", r"javascript|js"),
    ("TypeScript", r"typescript"),
    ("React", r"react\.js|reactjs|react"),
    ("Node.js", r"node\.js|nodejs"),
    ("Machine Learning", r"machine[\s\-]+learning|ml"),
    ("Java", r"java"),
    ("Spring Boot", r"spring[\s\-]+boot"),
    ("Spring", r"spring"),
    ("C#", r"c\#"),
    (".NET", r"\.net|dotnet"),
    ("Go", r"golang"),
    ("AWS", r"amazon[\s]+web[\s]+services|aws"),
    ("Azure", r"azure"),
    ("GCP", r"google[\s]+cloud[\s]+platform|gcp"),
    ("Snowflake", r"snowflake"),
    ("Spark", r"apache[\s]+spark|spark"),
    ("Kafka", r"apache[\s]+kafka|kafka"),
    ("MySQL", r"mysql"),
    ("MongoDB", r"mongodb"),
    ("Redis", r"redis"),
    ("Docker", r"docker"),
    ("Kubernetes", r"kubernetes|k8s"),
    ("Git", r"git"),
    ("CI/CD", r"ci/cd"),
    ("HTML", r"html"),
    ("CSS", r"css"),
    ("GraphQL", r"graphql"),
    ("Excel", r"microsoft[\s]+excel|excel"),
    ("Tableau", r"tableau"),
    ("Power BI", r"power[\s\-]*bi|powerbi"),
    ("pandas", r"pandas"),
    ("NumPy", r"numpy"),
    ("Agile", r"agile"),
    ("Stakeholder", r"stakeholders?"),
]

_ANNUALIZE_MULTIPLIERS: dict[str, float] = {
    "hour": 2080.0, "hours": 2080.0, "hourly": 2080.0,
    "day": 260.0, "days": 260.0, "daily": 260.0,
    "week": 52.0, "weeks": 52.0, "weekly": 52.0,
    "month": 12.0, "months": 12.0, "monthly": 12.0,
    "annual": 1.0, "annually": 1.0, "yearly": 1.0, "annum": 1.0,
    "year": 1.0, "years": 1.0, "unknown": 1.0, "": 1.0,
}

_DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y",
)


def canonical_skill(skill: str) -> str:
    """Map a skill spelling to its canonical form; unknown names pass through trimmed."""
    if skill is None:
        return ""
    text = str(skill).strip()
    if not text:
        return ""
    key = re.sub(r"\s+", " ", text.lower())
    return SKILL_ALIASES.get(key, text)


def normalize_skills(skills: Iterable[str] | None) -> list[str]:
    """Canonicalize skills, deduplicate, preserve first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for skill in skills or []:
        canonical = canonical_skill(skill)
        if canonical and canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return result


def extract_skills_from_text(text: str) -> list[str]:
    """Keyword-scan free text for known skills (case-insensitive, whole-phrase)."""
    if not text:
        return []
    body = str(text)
    matches: list[tuple[int, int, str]] = []
    for canonical, pattern in _SKILL_PATTERNS:
        for match in re.finditer(rf"\b(?:{pattern})\b", body, flags=re.IGNORECASE):
            # "js" inside "React.js" / "Node.js" is not standalone JavaScript.
            if (
                match.group(0).lower() == "js"
                and match.start() > 0
                and body[match.start() - 1] == "."
            ):
                continue
            matches.append((match.start(), match.end(), canonical))
    # Keep a non-overlapping set, longest match first at any given start.
    matches.sort(key=lambda m: (m[0], -(m[1] - m[0])))
    accepted: list[tuple[int, int, str]] = []
    occupied_end = -1
    for start, end, canonical in matches:
        if start < occupied_end:
            continue
        accepted.append((start, end, canonical))
        occupied_end = end
    return normalize_skills([c for _, _, c in accepted])


def _field(posting: Any, *names: str) -> Any:
    """Fetch the first present field from a dict or an object."""
    for name in names:
        if isinstance(posting, Mapping):
            if posting.get(name) is not None:
                return posting.get(name)
        elif getattr(posting, name, None) is not None:
            return getattr(posting, name)
    return None


def _display(value: Any) -> str:
    """Company/location/category values may be strings or {'display_name': ...} dicts."""
    if value is None:
        return ""
    if isinstance(value, Mapping):
        for key in ("display_name", "label", "name", "title", "tag", "value"):
            if value.get(key):
                return str(value.get(key)).strip()
        return ""
    nested = getattr(value, "display_name", None) or getattr(value, "label", None)
    if nested:
        return str(nested).strip()
    return str(value).strip()


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _norm_key_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def dedupe_postings(postings: Iterable[Any] | None) -> list[dict[str, Any]]:
    """Normalize raw or pre-normalized postings and drop duplicates (first wins).

    Dedupe key is the explicit posting_id when present, otherwise the
    normalized (title, company, location) triple.
    """
    result: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for posting in postings or []:
        title = str(_field(posting, "title", "normalized_title") or "").strip()
        company = _display(_field(posting, "company", "company_name"))
        location = _display(_field(posting, "location"))
        description = str(_field(posting, "description") or "")
        created_raw = _field(posting, "created", "created_at", "date_posted")
        if isinstance(created_raw, (datetime, date)):
            created = created_raw.isoformat()
        else:
            created = str(created_raw or "")
        category_raw = _field(posting, "category")
        category = _display(category_raw) if isinstance(category_raw, (Mapping, str)) or category_raw is not None else ""

        salary_min = _as_float(_field(posting, "salary_min", "salary_minimum", "min_salary"))
        if salary_min is None and _field(posting, "salary_min") is not None:
            salary_min = _field(posting, "salary_min")  # type: ignore[assignment]
        salary_max = _as_float(_field(posting, "salary_max", "salary_maximum", "max_salary"))
        if salary_max is None and _field(posting, "salary_max") is not None:
            salary_max = _field(posting, "salary_max")  # type: ignore[assignment]

        currency_raw = _field(posting, "salary_currency", "currency")
        salary_currency = str(currency_raw).strip().upper() if currency_raw else ""
        period_raw = _field(posting, "salary_period", "period")
        salary_period = str(period_raw).strip().lower() if period_raw else ""

        explicit_id = _field(posting, "posting_id", "id")
        if explicit_id is not None and str(explicit_id) != "":
            posting_id = str(explicit_id)
            dedupe_key: Any = ("id", posting_id)
        else:
            digest = hashlib.sha1(
                f"{title}|{company}|{location}|{created}".encode("utf-8")
            ).hexdigest()[:16]
            posting_id = digest
            dedupe_key = (
                "tuple",
                _norm_key_text(title),
                _norm_key_text(company),
                _norm_key_text(location),
            )
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        result.append(
            {
                "posting_id": posting_id,
                "title": title,
                "company": company,
                "location": location,
                "description": description,
                "salary_min": salary_min,
                "salary_max": salary_max,
                "salary_currency": salary_currency,
                "salary_period": salary_period,
                "created": created,
                "redirect_url": str(_field(posting, "redirect_url", "url", "link") or ""),
                "category": category,
            }
        )
    return result


def convert_amount(amount: float, from_ccy: str | None, to_ccy: str | None) -> float:
    """Convert via FX_RATES_TO_USD; an unknown currency leaves amount unchanged."""
    value = float(amount)
    source = (from_ccy or "").strip().upper()
    target = (to_ccy or "").strip().upper()
    if source not in FX_RATES_TO_USD or target not in FX_RATES_TO_USD:
        return value
    return value * FX_RATES_TO_USD[source] / FX_RATES_TO_USD[target]


def annualize(amount: float, period: str | None) -> float:
    """Annualize an amount paid hourly/daily/weekly/monthly; unknown means annual."""
    key = (period or "").strip().lower()
    return float(amount) * _ANNUALIZE_MULTIPLIERS.get(key, 1.0)


def salary_midpoint_annual(posting: Mapping[str, Any], target_ccy: str) -> float | None:
    """Annualized midpoint salary in target_ccy, or None when unavailable/implausible."""
    values: list[float] = []
    for field in ("salary_min", "salary_max"):
        amount = _as_float(posting.get(field))
        if amount is None:
            continue
        converted = convert_amount(amount, posting.get("salary_currency"), target_ccy)
        values.append(annualize(converted, posting.get("salary_period")))
    if not values:
        return None
    midpoint = sum(values) / len(values)
    usd_equiv = convert_amount(midpoint, target_ccy, "USD")
    if midpoint <= 0 or usd_equiv > 3_000_000:
        return None
    return float(midpoint)


def confidence_for_count(count: int, kind: str = "postings") -> str:
    """Map a count to High/Medium/Low using CONFIDENCE_THRESHOLDS."""
    if kind == "pay":
        high, medium = CONFIDENCE_THRESHOLDS["high_pay"], CONFIDENCE_THRESHOLDS["medium_pay"]
    else:
        high, medium = (
            CONFIDENCE_THRESHOLDS["high_postings"],
            CONFIDENCE_THRESHOLDS["medium_postings"],
        )
    if count >= high:
        return "High"
    if count >= medium:
        return "Medium"
    return "Low"


def _parse_datetime(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day)
    else:
        text = str(value).strip()
        if not text:
            return None
        parsed = None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            for fmt in _DATE_FORMATS:
                try:
                    parsed = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
        if parsed is None:
            return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolation percentile (numpy 'linear' method)."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[int(rank)])
    fraction = rank - low
    return float(sorted_values[low] + (sorted_values[high] - sorted_values[low]) * fraction)


def aggregate_metrics(
    postings: Iterable[Any] | None,
    extractions: Iterable[Any] | None,
    target_currency: str = "USD",
) -> dict[str, Any]:
    """Compute the deterministic metrics dict consumed by the brief prompt."""
    currency = (target_currency or "USD").strip().upper() or "USD"
    deduped = dedupe_postings(postings)

    extraction_by_id: dict[str, Any] = {}
    for extraction in extractions or []:
        ext_id = _field(extraction, "posting_id", "id")
        if ext_id is not None:
            extraction_by_id[str(ext_id)] = extraction

    def is_relevant(posting: Mapping[str, Any]) -> bool:
        extraction = extraction_by_id.get(posting["posting_id"])
        if extraction is None:
            return True  # missing extraction counts as relevant
        flag = _field(extraction, "is_relevant")
        return True if flag is None else bool(flag)

    relevant = [p for p in deduped if is_relevant(p)]
    relevant_count = len(relevant)

    # Recency is relative to the newest posting date in the relevant set.
    parsed_dates = {p["posting_id"]: _parse_datetime(p.get("created")) for p in relevant}
    max_date = max((d for d in parsed_dates.values() if d is not None), default=None)
    recency = {"last_7_days": 0, "last_14_days": 0, "last_30_days": 0, "older_or_unknown": 0}
    for posting in relevant:
        created_dt = parsed_dates[posting["posting_id"]]
        if created_dt is None or max_date is None:
            recency["older_or_unknown"] += 1
            continue
        age_days = (max_date - created_dt).days
        if age_days <= 7:
            recency["last_7_days"] += 1
        elif age_days <= 14:
            recency["last_14_days"] += 1
        elif age_days <= 30:
            recency["last_30_days"] += 1
        else:
            recency["older_or_unknown"] += 1

    employer_counts = Counter(p["company"] for p in relevant if p["company"])
    top_employers = [
        {"company": company, "count": count}
        for company, count in sorted(employer_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    ]

    salaries = sorted(
        value
        for value in (salary_midpoint_annual(p, currency) for p in relevant)
        if value is not None
    )
    disclosed_count = len(salaries)
    pay_disclosure_pct = round(disclosed_count / relevant_count * 100.0, 1) if relevant_count else 0.0
    compensation = None
    if salaries:
        compensation = {
            "count": disclosed_count,
            "pay_disclosure_pct": pay_disclosure_pct,
            "min": float(salaries[0]),
            "p25": _percentile(salaries, 25),
            "median": _percentile(salaries, 50),
            "p75": _percentile(salaries, 75),
            "max": float(salaries[-1]),
            "currency": currency,
            "period": "annual",
        }

    skill_counts: Counter[str] = Counter()
    for posting in relevant:
        extraction = extraction_by_id.get(posting["posting_id"])
        if extraction is not None:
            skills = normalize_skills(_field(extraction, "canonical_skills", "skills") or [])
        else:
            skills = extract_skills_from_text(f"{posting['title']}\n{posting['description']}")
        for skill in skills:  # once per posting: normalize_skills already dedupes
            skill_counts[skill] += 1
    top_skills = [
        {
            "skill": skill,
            "count": count,
            "pct": round(count / relevant_count * 100.0, 1) if relevant_count else 0.0,
        }
        for skill, count in sorted(skill_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    return {
        "target_currency": currency,
        "total_fetched_deduped": len(deduped),
        "relevant_count": relevant_count,
        "recency": recency,
        "top_employers": top_employers,
        "compensation": compensation,
        "top_skills": top_skills,
        "disclosed_count": disclosed_count,
        "pay_disclosure_pct": pay_disclosure_pct,
    }
