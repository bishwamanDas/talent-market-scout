"""Render a MarketBrief as Markdown / JSON.

Rendering is a pure function of the brief (and optional computed metrics):
no LLM, no I/O. Numbers shown here come from the deterministic metrics dict
or from the brief's own insight posting_counts.
"""

from __future__ import annotations

from typing import Any


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _fmt_money(value: Any) -> str:
    try:
        return f"{float(value):,.0f}"
    except (TypeError, ValueError):
        return str(value)


def _bullet_list(items: Any) -> list[str]:
    lines: list[str] = []
    for item in items or []:
        if isinstance(item, dict):
            question = item.get("question") or item.get("q") or ""
            answer = item.get("answer") or item.get("a") or ""
            if question or answer:
                lines.append(f"- Q: {question}")
                lines.append(f"  A: {answer}")
            else:
                lines.append(f"- {item}")
        else:
            lines.append(f"- {item}")
    return lines


def render_markdown(brief: Any, metrics: dict | None = None) -> str:
    """Render a MarketBrief (model or dict) as a Markdown brief."""
    if brief is None:
        return "# Talent Market Brief\n\nNo brief was produced for this run.\n"

    recommendations = _get(brief, "recommendations")
    suggested_title = _get(recommendations, "suggested_job_title") or "Requested role"
    summary = _get(brief, "summary") or ""
    insights = _get(brief, "insights") or []
    outlook = _get(brief, "hiring_outlook")
    run_notes = _get(brief, "run_notes")

    lines: list[str] = [f"# {suggested_title} — Market Brief", ""]
    if summary:
        lines += ["## Summary", "", str(summary), ""]

    lines += ["## Insights", ""]
    if insights:
        for insight in insights:
            title = _get(insight, "title") or "Insight"
            detail = _get(insight, "detail") or ""
            confidence = _get(insight, "confidence") or ""
            count = _get(insight, "posting_count")
            meta = f" ({confidence} confidence, {count} postings)" if count is not None else ""
            lines.append(f"### {title}{meta}")
            lines.append("")
            if detail:
                lines.append(str(detail))
                lines.append("")
    else:
        lines += ["No insights were produced.", ""]

    lines += ["## Recommendations", ""]
    if recommendations is not None:
        salary_band = _get(recommendations, "salary_band")
        top_skills = _get(recommendations, "top_skills") or []
        if suggested_title:
            lines.append(f"- **Suggested job title:** {suggested_title}")
        if salary_band:
            lines.append(f"- **Salary band:** {salary_band}")
        if top_skills:
            lines.append("- **Top skills:** " + ", ".join(str(s) for s in top_skills))
        if not any([salary_band, top_skills]):
            lines.append("- No specific recommendations were produced.")
    lines.append("")

    lines += ["## Hiring outlook", ""]
    if outlook is not None:
        label = _get(outlook, "label") or ""
        reason = _get(outlook, "reason") or ""
        lines.append(f"**{label}**" + (f" — {reason}" if reason else ""))
    else:
        lines.append("No outlook was produced.")
    lines.append("")

    if metrics:
        lines += ["## Metrics", ""]
        relevant = metrics.get("relevant_count")
        fetched = metrics.get("total_fetched_deduped")
        disclosed = metrics.get("disclosed_count", 0)
        pct = metrics.get("pay_disclosure_pct", 0)
        currency = metrics.get("target_currency") or "USD"
        if fetched is not None or relevant is not None:
            lines.append(f"- Postings fetched (after deduplication): {fetched}")
            lines.append(f"- Relevant postings analysed: {relevant}")
        lines.append(
            f"- Salary disclosed in {disclosed} postings ({pct:.1f}% of relevant), "
            f"converted to {currency}."
        )
        compensation = metrics.get("compensation")
        if compensation:
            lines.append(
                "- Compensation (annual, {ccy}): min {min}, p25 {p25}, median {median}, "
                "p75 {p75}, max {max} (n={n})".format(
                    ccy=compensation.get("currency") or currency,
                    min=_fmt_money(compensation.get("min")),
                    p25=_fmt_money(compensation.get("p25")),
                    median=_fmt_money(compensation.get("median")),
                    p75=_fmt_money(compensation.get("p75")),
                    max=_fmt_money(compensation.get("max")),
                    n=compensation.get("count"),
                )
            )
        else:
            lines.append("- Compensation: not disclosed in the fetched postings.")
        recency = metrics.get("recency") or {}
        if recency:
            lines.append(
                "- Recency (vs newest posting): "
                f"last 7 days {recency.get('last_7_days', 0)}, "
                f"last 14 days {recency.get('last_14_days', 0)}, "
                f"last 30 days {recency.get('last_30_days', 0)}, "
                f"older/unknown {recency.get('older_or_unknown', 0)}."
            )
        employers = metrics.get("top_employers") or []
        if employers:
            lines.append(
                "- Top employers: "
                + ", ".join(
                    f"{e.get('company')} ({e.get('count')})" for e in employers if isinstance(e, dict)
                )
            )
        top_skills = metrics.get("top_skills") or []
        if top_skills:
            lines.append("- Top skills by posting share:")
            for entry in top_skills:
                if isinstance(entry, dict):
                    noun = "posting" if entry.get("count") == 1 else "postings"
                    lines.append(
                        f"  - {entry.get('skill')}: {entry.get('count')} {noun} "
                        f"({entry.get('pct', 0):.1f}%)"
                    )
        lines.append("")

    if run_notes is not None:
        printed = 0
        qa = _get(run_notes, "clarification_qa") or []
        if qa:
            if not printed:
                lines += ["## Run notes", ""]
                printed = 1
            lines.append("Clarifying questions asked:")
            lines.append("")
            lines += _bullet_list(qa)
            lines.append("")
        facts = []
        fetched_n = _get(run_notes, "postings_fetched")
        analysed_n = _get(run_notes, "postings_analysed")
        attempts = _get(run_notes, "broaden_attempts")
        thresholds = _get(run_notes, "confidence_thresholds_used")
        if fetched_n:
            facts.append(f"Postings fetched: {fetched_n}")
        if analysed_n is not None:
            facts.append(f"Postings analysed: {analysed_n}")
        if attempts:
            facts.append(f"Search broadened {attempts} time(s)")
        if thresholds:
            facts.append(f"Confidence thresholds: {thresholds}")
        if facts:
            if not printed:
                lines += ["## Run notes", ""]
                printed = 1
            lines += _bullet_list(facts)
            lines.append("")
        limitations = _get(run_notes, "assumptions_and_limitations") or []
        if limitations:
            if not printed:
                lines += ["## Run notes", ""]
                printed = 1
            lines.append("Assumptions and limitations:")
            lines.append("")
            lines += _bullet_list(limitations)
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def brief_json(brief: Any) -> dict:
    """Return a JSON-serializable dict for a MarketBrief (model or dict)."""
    if brief is None:
        return {}
    if isinstance(brief, dict):
        return dict(brief)
    if hasattr(brief, "model_dump"):
        try:
            return brief.model_dump(mode="json")
        except TypeError:
            return brief.model_dump()
    return {"value": str(brief)}


__all__ = ["brief_json", "render_markdown"]
