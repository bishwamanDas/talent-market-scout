"""Generate the committed sample briefs under samples/.

Modes:
  fixture  Deterministic and offline: postings come from
           tests/fixtures/adzuna_sample.json and the LLM factory always
           raises, so the graph's deterministic fallbacks drive the run.
           The outputs are schema-validated MarketBriefs, but the wording
           is template-generated — they are NOT live LLM output.
  live     Real Adzuna search + configured LLM via build_graph(). Fails
           fast with exit code 2 when credentials are missing.

Usage:
  python scripts/generate_samples.py [--mode fixture|live]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.store.memory import InMemoryStore  # noqa: E402
from langgraph.types import Command  # noqa: E402

from talent_scout.analytics import dedupe_postings  # noqa: E402
from talent_scout.config import get_settings  # noqa: E402
from talent_scout.graph import _checkpoint_serde, build_graph  # noqa: E402
from talent_scout.rendering import render_markdown  # noqa: E402

FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "adzuna_sample.json"
_REFERENCE_DATE = datetime(2026, 12, 1, tzinfo=timezone.utc)
_STOPWORDS = {
    "the", "and", "for", "with", "role", "roles", "job", "jobs", "in", "at",
    "a", "an", "senior", "junior", "lead",
}


@lru_cache(maxsize=1)
def _fixture_postings() -> tuple[dict, ...]:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return tuple(dedupe_postings(data.get("results") or []))


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z][a-z\-]*", (text or "").lower())
            if len(t) > 2 and t not in _STOPWORDS}


def _age_ok(created: str, max_days_old: int) -> bool:
    try:
        created_dt = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
    except ValueError:
        return True  # unparseable dates are kept, not silently dropped
    if created_dt.tzinfo is None:
        created_dt = created_dt.replace(tzinfo=timezone.utc)
    return (_REFERENCE_DATE - created_dt).days <= int(max_days_old)


def _is_analyst(posting: dict) -> bool:
    text = f"{posting.get('title', '')} {posting.get('location', '')}".lower()
    return "analyst" in text or "bangalore" in text or "bengaluru" in text


def _is_software(posting: dict) -> bool:
    text = f"{posting.get('title', '')} {posting.get('location', '')}".lower()
    markers = ("software", "developer", "engineer", "frontend", "backend",
               "full stack", "platform", "web developer")
    return "texas" in text or ", tx" in text or "austin" in text or "houston" in text or \
        any(m in text for m in markers)


def fixture_search_fn(what, where, country_code, max_days_old, target_postings):
    """Deterministic stand-in for Adzuna search over the local fixture."""
    postings = list(_fixture_postings())
    what_l = (what or "").lower()
    where_l = (where or "").lower()
    code = (country_code or "").lower()

    if "bangalore" in where_l or "bengaluru" in where_l or code == "in":
        pool = [p for p in postings if _is_analyst(p)]
    elif ("austin" in where_l or "texas" in where_l or "houston" in where_l
          or code == "us" and ("engineer" in what_l or "software" in what_l
                               or "developer" in what_l)):
        pool = [p for p in postings if _is_software(p) and not _is_analyst(p)]
    elif "analyst" in what_l:
        pool = [p for p in postings if _is_analyst(p)]
    elif "engineer" in what_l or "software" in what_l or "developer" in what_l:
        pool = [p for p in postings if _is_software(p) and not _is_analyst(p)]
    else:
        query_tokens = _tokens(f"{what} {where}")
        scored = []
        for posting in postings:
            haystack = _tokens(
                f"{posting.get('title', '')} {posting.get('location', '')} "
                f"{posting.get('description', '')}"
            )
            score = len(query_tokens & haystack)
            if score:
                scored.append((score, posting))
        scored.sort(key=lambda item: -item[0])
        pool = [p for _, p in scored]

    pool = [p for p in pool if _age_ok(str(p.get("created") or ""), max_days_old)]
    limit = int(target_postings) if target_postings else len(pool)
    if limit > 0:
        pool = pool[:limit]
    return [dict(p) for p in pool]


class _FailingLLM:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, prompt=None, *args, **kwargs):
        raise RuntimeError("fixture mode: deterministic fallback")


def failing_llm_factory(schema):
    """LLM factory whose invoke always raises, forcing graph fallbacks."""
    return _FailingLLM(schema)


def _interrupt_payload(result):
    if not isinstance(result, dict):
        return None
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    try:
        first = interrupts[0]
    except (TypeError, KeyError, IndexError):
        return None
    return getattr(first, "value", first)


def _normalise_qa_entries(entries) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for entry in entries or []:
        if isinstance(entry, dict):
            pairs.append((
                str(entry.get("question") or entry.get("q") or ""),
                str(entry.get("answer") or entry.get("a") or ""),
            ))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            pairs.append((str(entry[0]), str(entry[1])))
    return pairs


def _postings_analysed(result, metrics) -> int:
    if isinstance(metrics, dict) and metrics.get("relevant_count") is not None \
            and result.get("batch_analyses"):
        return len(result.get("batch_analyses") or [])
    if result.get("batch_analyses"):
        return len(result["batch_analyses"])
    if isinstance(metrics, dict) and metrics.get("relevant_count") is not None:
        return int(metrics["relevant_count"])
    return len(result.get("deduped_postings") or [])


def _match_answers(questions: list[str], answers: Any, offset: int) -> tuple[list[str], int]:
    if isinstance(answers, dict):
        matched: list[str] = []
        for q in questions:
            ql = q.lower()
            picked = ""
            for key, val in answers.items():
                if str(key).lower() in ql:
                    picked = str(val)
                    break
            matched.append(picked)
        return matched, offset
    remaining = list(answers)[offset:]
    round_answers = [str(a) for a in remaining[: len(questions)]]
    round_answers = (round_answers + [""] * len(questions))[: len(questions)]
    return round_answers, offset + len(round_answers)


def run_sample(request, answers, out_dir, mode="fixture"):
    """Run one sample request and write brief.json / brief.md / qa_transcript.md."""
    answers = dict(answers) if isinstance(answers, dict) else list(answers or [])
    if mode == "fixture":
        graph = build_graph(
            llm_factory=failing_llm_factory,
            search_fn=fixture_search_fn,
            checkpointer=InMemorySaver(serde=_checkpoint_serde()),
            store=InMemoryStore(),
        )
    elif mode == "live":
        graph = build_graph()
    else:
        raise ValueError(f"Unknown mode '{mode}' (expected 'fixture' or 'live')")

    out = Path(out_dir)
    config = {"configurable": {"thread_id": f"sample-{out.name}-{uuid.uuid4().hex[:8]}"}}
    initial = {
        "raw_request": request,
        "user_id": "sample-user",
        "confirm_plan": False,
        "intake": None,
        "is_ambiguous": False,
        "ambiguity_reasons": [],
        "clarifying_questions": [],
        "clarification_qa": [],
        "clarification_rounds": 0,
        "search_plan": None,
        "broaden_attempts": 0,
        "raw_postings": [],
        "deduped_postings": [],
        "batch_postings": [],
        "batch_analyses": [],
        "aggregated_metrics": None,
        "market_brief": None,
        "api_warnings": [],
        "assumptions": [],
    }
    result = graph.invoke(initial, config)

    answer_index = 0
    seen_clarifications: list[tuple[list[str], list[str]]] = []
    for _ in range(6):
        payload = _interrupt_payload(result)
        if payload is None:
            break
        if isinstance(payload, dict) and payload.get("type") == "plan_approval":
            resume: object = {"action": "approve"}
        elif isinstance(payload, dict) and (
            payload.get("type") == "clarification" or "questions" in payload
            or "clarifying_questions" in payload
        ):
            questions = list(
                payload.get("questions")
                or payload.get("clarifying_questions")
                or []
            )
            round_answers, answer_index = _match_answers(questions, answers, answer_index)
            seen_clarifications.append((questions, round_answers))
            resume = round_answers
        else:
            resume = {"action": "approve"}
        result = graph.invoke(Command(resume=resume), config)

    result = result or {}
    brief = result.get("market_brief")
    if brief is None:
        raise RuntimeError(f"Graph finished without a market_brief for request: {request!r}")
    metrics = result.get("aggregated_metrics") or {}

    out.mkdir(parents=True, exist_ok=True)
    try:
        brief_payload = brief.model_dump(mode="json")
    except TypeError:
        brief_payload = brief.model_dump()
    (out / "brief.json").write_text(
        json.dumps(brief_payload, indent=2, default=str), encoding="utf-8"
    )
    (out / "brief.md").write_text(render_markdown(brief, metrics), encoding="utf-8")

    qa_pairs = _normalise_qa_entries(result.get("clarification_qa"))
    if not qa_pairs and seen_clarifications:
        for questions, round_answers in seen_clarifications:
            qa_pairs.extend(zip(questions, round_answers))

    lines = [f"# QA transcript — {out.name}", "", f"**Request:** {request}", ""]
    if qa_pairs:
        lines.append("## Clarifying questions")
        lines.append("")
        for i, (question, answer) in enumerate(qa_pairs, start=1):
            lines.append(f"{i}. Q: {question}")
            lines.append(f"   A: {answer}")
        lines.append("")
    else:
        lines.append("No clarifying questions — the request was clear.")
        lines.append("")

    analysed = _postings_analysed(result, metrics)
    if mode == "fixture":
        source_line = (
            "Source: fixture mode (local tests/fixtures/adzuna_sample.json + "
            "deterministic fallback, no live LLM or Adzuna calls) — "
            f"{analysed} postings analysed."
        )
    else:
        source_line = (
            "Source: live mode (Adzuna search + configured LLM) — "
            f"{analysed} postings analysed."
        )
    lines.append(source_line)
    lines.append("")
    (out / "qa_transcript.md").write_text("\n".join(lines), encoding="utf-8")
    return out


def _live_credentials_ok(settings) -> tuple[bool, list[str]]:
    """Check get_settings() for usable Adzuna + LLM credentials."""
    def _value(name):
        return getattr(settings, name, None)

    missing: list[str] = []
    adzuna_id = _value("adzuna_app_id")
    adzuna_key = _value("adzuna_app_key")
    if not adzuna_id:
        missing.append("ADZUNA_APP_ID")
    if not adzuna_key:
        missing.append("ADZUNA_APP_KEY")

    provider = str(_value("llm_provider") or "gemini").lower()
    api_key_for = getattr(settings, "api_key_for", None)
    llm_key = None
    if callable(api_key_for):
        try:
            llm_key = api_key_for(provider)
        except Exception:
            llm_key = None
    if not llm_key:
        for name in ("google_api_key", "anthropic_api_key", "openai_api_key"):
            llm_key = _value(name)
            if llm_key:
                break
    if not llm_key:
        missing.append("GOOGLE_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY (for LLM_PROVIDER)")
    return (not missing), missing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the sample briefs under samples/."
    )
    parser.add_argument(
        "--mode", choices=["fixture", "live"], default="fixture",
        help="fixture = offline deterministic samples (default); live = Adzuna + LLM",
    )
    args = parser.parse_args(argv)

    if args.mode == "live":
        try:
            settings = get_settings()
        except Exception as exc:
            print(f"Error: could not load settings for live mode: {exc}", file=sys.stderr)
            return 2
        ok, missing = _live_credentials_ok(settings)
        if not ok:
            print(
                "Error: live mode requires credentials in .env (see .env.example). "
                f"Missing: {', '.join(missing)}.",
                file=sys.stderr,
            )
            return 2

    samples_dir = REPO_ROOT / "samples"
    clear_dir = run_sample(
        "Data Analyst, Bangalore", [], samples_dir / "clear_data_analyst_bangalore",
        mode=args.mode,
    )
    print(f"Wrote {clear_dir}")
    ambiguous_dir = run_sample(
        "Engineer, Texas",
        {
            "discipline": "Software engineer",
            "role": "Software engineer",
            "senior": "Mid-level",
            "level": "Mid-level",
            "city": "Austin, Texas",
            "texas": "Austin, Texas",
            "where": "Austin, Texas",
        },
        samples_dir / "ambiguous_engineer_texas",
        mode=args.mode,
    )
    print(f"Wrote {ambiguous_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
