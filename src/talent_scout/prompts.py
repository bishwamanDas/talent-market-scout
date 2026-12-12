"""Prompt builders for intake, search planning, extraction, and the brief.

All builders return plain strings. Embedded JSON is placed on a single
line after a fixed landmark (INTAKE_JSON / POSTINGS_JSON / METRICS_JSON)
so downstream parsing stays simple and deterministic.
"""

from __future__ import annotations

from typing import Any

PROMPT_VERSION = "1.0"

_INTAKE_EXAMPLE = (
    'INTAKE_JSON: {"intake": {"role": "...", "location": "...", '
    '"country_code": "", "seniority": null, "work_mode": null, '
    '"target_currency": null}, "is_ambiguous": false, '
    '"ambiguity_reasons": [], "clarifying_questions": []}'
)

_UPDATE_EXAMPLE = (
    'INTAKE_JSON: {"role": null, "location": null, "country_code": null, '
    '"seniority": null, "work_mode": null, "target_currency": null, '
    '"assumptions": []}'
)


def _format_qa(questions: Any, answers: Any) -> str:
    """Render questions/answers (list, dict, or list-of-dicts) as Q/A lines."""
    if isinstance(questions, dict):
        pairs = [(str(q), str(a)) for q, a in questions.items()]
    elif isinstance(answers, dict) and questions:
        pairs = [(str(q), str(answers.get(q, ""))) for q in questions]  # type: ignore[union-attr]
    elif isinstance(questions, (list, tuple)):
        if isinstance(answers, (list, tuple)):
            pairs = [
                (str(q), str(answers[i]) if i < len(answers) else "")
                for i, q in enumerate(questions)
            ]
        elif answers:
            pairs = [(str(q), str(answers)) for q in questions]
        else:
            pairs = [(str(q), "") for q in questions]
    else:
        pairs = [(str(questions), str(answers or ""))]
    if not pairs:
        return "- (no clarifying questions were asked)"
    return "\n".join(f"- Q: {q}\n  A: {a}" for q, a in pairs)


def intake_prompt(raw_request: str, stored_currency: str | None = None) -> str:
    stored = stored_currency or ""
    return (
        "You parse a hiring team's free-text request into structured intake data.\n"
        "Rules:\n"
        "- Extract role and location exactly as a job search would need them; "
        "trim whitespace. Set country_code to an ISO code only when clearly "
        "implied, otherwise \"\".\n"
        "- Use STORED_CURRENCY as target_currency when the request does not "
        "state a currency; otherwise leave target_currency null.\n"
        "- \"Data Analyst, Bangalore\" is clear: a specific role and a city, "
        "so is_ambiguous=false.\n"
        "- \"Engineer, Texas\" is ambiguous: the discipline is unknown, the "
        "seniority is unknown, and Texas is a state, not a city. Mark it "
        "ambiguous and ask about discipline/seniority and city-vs-state "
        "(whether they mean a specific city, the whole state, or remote).\n"
        "- Mark is_ambiguous=true when a reasonable search cannot be planned "
        "without guessing a discipline or a place. Then list ambiguity_reasons "
        "and 1-3 clarifying_questions (between 1 and 3, never more).\n"
        "- When clear, clarifying_questions must be empty.\n"
        "Reply with exactly one line in this format (single-line JSON):\n"
        f"{_INTAKE_EXAMPLE}\n"
        f"REQUEST: {raw_request}\n"
        f"STORED_CURRENCY: {stored}"
    )


def clarification_update_prompt(raw_request: str, questions: Any, answers: Any) -> str:
    return (
        "You update structured intake data using a team's answers to your "
        "clarifying questions.\n"
        "Rules:\n"
        "- Fill only fields the answers support; leave unsupported fields null.\n"
        "- Record any inference you must make in assumptions; do not invent "
        "a discipline, seniority, or city the team did not state.\n"
        "- Keep role/location wording searchable (a job title and a place).\n"
        "Reply with exactly one line in this format (single-line JSON with "
        "the IntakeUpdate shape):\n"
        f"{_UPDATE_EXAMPLE}\n"
        f"REQUEST: {raw_request}\n"
        "CLARIFYING Q&A:\n"
        f"{_format_qa(questions, answers)}"
    )


def search_plan_prompt(intake_json: str) -> str:
    return (
        "You turn structured intake data into a job-search plan.\n"
        "Rules:\n"
        "- title_variants: 1 to 2 close title spellings/synonyms a job board "
        "would list for this role (vary seniority wording only if intake says so).\n"
        "- location and country_code: copy from intake; keep a city/state "
        "exactly as given rather than guessing a nearby city.\n"
        "- max_days_old defaults to 30 and target_postings to 50 unless the "
        "intake implies otherwise.\n"
        "Reply with a single JSON object with keys title_variants, location, "
        "country_code, max_days_old, target_postings.\n"
        f"INTAKE_JSON: {intake_json}"
    )


def batch_prompt(postings_json: str, intake_json: str) -> str:
    return (
        "You judge job postings against an intake request and extract skills.\n"
        "Rules:\n"
        "- Judge each posting on its own title and description: is_relevant=true "
        "only when it plausibly matches the requested role/location; otherwise "
        "false. When in doubt on a close title match, mark true.\n"
        "- canonical_skills: skills the posting actually asks for, "
        "canonicalized (Postgres->PostgreSQL, JS->JavaScript, "
        "React.js->React; also nodejs->Node.js, ml->Machine Learning). "
        "Skills must be unique per posting after canonicalization \u2014 no "
        "duplicates, no Postgres and PostgreSQL side by side.\n"
        "- normalized_title: the posting title cleaned up (trimmed, consistent casing).\n"
        "- Return one extraction per posting, with the same posting_id as the input.\n"
        "Reply with a JSON object of the shape "
        "{\"postings\": [{\"posting_id\": \"...\", \"is_relevant\": true, "
        "\"canonical_skills\": [\"...\"], \"normalized_title\": \"...\"}]}.\n"
        f"INTAKE_JSON: {intake_json}\n"
        f"POSTINGS_JSON: {postings_json}"
    )


def brief_prompt(metrics_json: str, intake_json: str, samples_json: str = "") -> str:
    lines = [
        "You write a concise market brief for a hiring team from computed metrics.",
        "Rules:",
        "- Use only the counts, percentages, and salary figures in METRICS_JSON. "
        "Do not invent or estimate anything that is not present; if a metric "
        "is missing, say it was not disclosed.",
        "- Format currency amounts and salary bands cleanly with the currency "
        "code, comma-separated whole units, and no trailing '.0' or fractional "
        "decimals (for example, 'INR 600,000 – 1,950,000 annual' or 'USD 157,850' "
        "or 'USD 69,013 – 217,550 annual'), and write percentages cleanly (e.g., '12.2%').",
        "- Confidence thresholds (verbatim): high_postings=30, medium_postings=10, "
        "high_pay=15, medium_pay=5. High means at or above the high threshold, "
        "Medium at or above the medium threshold, otherwise Low.",
        "- Give exactly one hiring outlook (one label only): Favourable, "
        "Competitive, or Hard to fill, with a reason grounded in the metrics.",
        "- Recommendations must use the top skills and salary band from the "
        "metrics; name a suggested_job_title close to the requested role.",
        "- Keep claims tied to posting_count: an Insight's posting_count must "
        "be a count from METRICS_JSON.",
        "Reply with a single JSON object with keys summary, insights "
        "(title, detail, confidence, posting_count), recommendations "
        "(suggested_job_title, salary_band, top_skills), and hiring_outlook "
        "(label, reason).",
        f"INTAKE_JSON: {intake_json}",
        f"METRICS_JSON: {metrics_json}",
    ]
    if samples_json:
        lines.append(f"SAMPLES_JSON: {samples_json}")
    return "\n".join(lines)
