"""LangGraph workflow for Talent Market Scout.

Flow: intake -> (clarify interrupt) -> plan_search -> (confirm_plan interrupt)
-> fetch -> (broaden loop) -> analyse_batch (Send fan-out per batch)
-> aggregate_and_brief.

Every LLM call goes through ``llm_factory(schema)`` returning an object with
``invoke(prompt: str)``. If that call is unavailable or raises, the node falls
back to a deterministic builder so fixture/offline runs still produce a
schema-valid MarketBrief.
"""

from __future__ import annotations

import json
import operator
import re
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from .analytics import (
    aggregate_metrics,
    confidence_for_count,
    dedupe_postings,
    extract_skills_from_text,
)
from .config import (
    BATCH_SIZE,
    CONFIDENCE_THRESHOLDS,
    DEFAULT_MODELS,
    MAX_BROADEN_ATTEMPTS,
    MIN_POSTINGS_THRESHOLD,
    default_currency_for_country,
    get_settings,
)
from .prompts import (
    batch_prompt,
    brief_prompt,
    clarification_update_prompt,
    intake_prompt,
    search_plan_prompt,
)
from .schemas import (
    BatchExtraction,
    BatchResult,
    BriefCore,
    HiringOutlook,
    Insight,
    IntakeAssessment,
    IntakeData,
    IntakeUpdate,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from .tools.adzuna import fetch_adzuna_postings, infer_country_code, search_jobs_adzuna


class ScoutState(TypedDict, total=False):
    raw_request: str
    user_id: str
    confirm_plan: bool
    intake: IntakeData
    is_ambiguous: bool
    ambiguity_reasons: list[str]
    clarifying_questions: list[str]
    clarification_qa: list[dict[str, str]]
    clarification_rounds: int
    search_plan: SearchPlan
    broaden_attempts: int
    raw_postings: list[dict]
    deduped_postings: list[dict]
    batch_postings: list[dict]
    batch_analyses: Annotated[list[BatchExtraction], operator.add]
    aggregated_metrics: dict
    market_brief: MarketBrief
    api_warnings: Annotated[list[str], operator.add]
    assumptions: Annotated[list[str], operator.add]


# ---------------------------------------------------------------------------
# Routing functions (module level: referenced by the graph and the docs)
# ---------------------------------------------------------------------------

def route_after_intake(state: ScoutState) -> str:
    """Ask clarifying questions once when intake is ambiguous."""
    if state.get("is_ambiguous") and int(state.get("clarification_rounds") or 0) < 1:
        return "clarify"
    return "plan_search"


def route_after_plan(state: ScoutState) -> str:
    """Stop for human approval of the search plan only when requested."""
    return "confirm_plan" if state.get("confirm_plan") else "fetch"


def route_after_fetch(state: ScoutState):
    """Broaden when too few postings, else fan out batches with Send."""
    deduped = state.get("deduped_postings") or []
    attempts = int(state.get("broaden_attempts") or 0)
    if len(deduped) < MIN_POSTINGS_THRESHOLD and attempts < MAX_BROADEN_ATTEMPTS:
        return "broaden"
    if not deduped:
        return "aggregate_and_brief"
    intake = state.get("intake")
    return [
        Send("analyse_batch", {"batch_postings": chunk, "intake": intake})
        for chunk in _chunks(deduped, BATCH_SIZE)
    ]


def _chunks(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)] if items else []


# ---------------------------------------------------------------------------
# Deterministic fallbacks (used when the LLM is unavailable / fixture mode)
# ---------------------------------------------------------------------------

_US_STATES = {
    "texas", "california", "florida", "new york", "washington", "colorado",
    "arizona", "illinois", "massachusetts", "georgia", "virginia", "ohio",
    "pennsylvania", "north carolina", "new jersey", "minnesota", "utah",
    "oregon", "nevada", "michigan",
}

_SENIORITY_WORDS = (
    "senior", "junior", "lead", "principal", "staff", "mid-level", "mid level", "entry",
)

_TOKEN_RE = re.compile(r"[a-z][a-z\-]*")
_CURRENCY_RE = re.compile(r"\b(EUR|USD|GBP|INR|CAD|AUD|SGD|JPY|AED)\b")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _detect_currency(text: str, fallback: str | None = None) -> str | None:
    match = _CURRENCY_RE.search(text or "")
    if match:
        return match.group(1)
    return fallback


def _detect_seniority(text: str) -> str | None:
    lower = (text or "").lower()
    for word in _SENIORITY_WORDS:
        if word in lower:
            return "Mid-level" if word == "mid level" else word.capitalize()
    return None


def _fallback_assessment(raw_request: str, stored_currency: str | None = None) -> IntakeAssessment:
    parts = [p.strip() for p in (raw_request or "").split(",") if p.strip()]
    role = parts[0] if parts else ""
    location = ", ".join(parts[1:]) if len(parts) > 1 else ""
    seniority = _detect_seniority(raw_request)
    work_mode = "Remote" if "remote" in (raw_request or "").lower() else None

    generic_role = role.strip().lower() in {
        "", "engineer", "developer", "software", "analyst", "manager", "consultant",
    }
    state_only = location.strip().lower() in _US_STATES

    reasons: list[str] = []
    questions: list[str] = []
    if generic_role:
        reasons.append(
            f"Role '{role or 'unspecified'}' does not say which discipline to search for."
        )
        questions.append(
            "What specific role title should I search for (for example, Software Engineer or Data Analyst)?"
        )
    if generic_role and not seniority:
        # Seniority alone does not make a specific role+city request ambiguous
        # ("Data Analyst, Bangalore" is clear); ask only alongside a generic role.
        reasons.append("Seniority level was not specified.")
        questions.append(
            "What seniority level is expected (for example, Mid-level or Senior)?"
        )
    if state_only:
        reasons.append(f"Location '{location}' is a state, not a city.")
        questions.append(
            f"Which city in {location} should I focus on, or should I search the whole state / remote?"
        )
    elif not location:
        reasons.append("No location was specified.")
        questions.append("Which city location should I focus the search on?")

    intake = IntakeData(
        role=role or "unspecified role",
        location=location,
        country_code=infer_country_code(location) if location else "",
        seniority=seniority,
        work_mode=work_mode,
        target_currency=_detect_currency(raw_request, stored_currency),
    )
    return IntakeAssessment(
        intake=intake,
        is_ambiguous=bool(questions),
        ambiguity_reasons=reasons[:3],
        clarifying_questions=questions[:3],
    )


def _fallback_update(
    raw_request: str,
    questions: list[str],
    answers: list[str],
    previous: IntakeData | None,
) -> IntakeUpdate:
    role = location = seniority = work_mode = currency = None
    for question, answer in zip(questions, answers):
        text = (answer or "").strip()
        if not text:
            continue
        q = (question or "").lower()
        if "role" in q or "title" in q or "discipline" in q:
            role = text
        elif "senior" in q or "level" in q:
            seniority = text
        elif "city" in q or "location" in q or "where" in q:
            location = text
        elif "remote" in q or "mode" in q or "work" in q:
            work_mode = text
    joined = " ".join(answers).lower()
    if role is None and "software" in joined:
        role = "Software Engineer"
    if role is None and "data analyst" in joined:
        role = "Data Analyst"
    if seniority is None and "mid" in joined:
        seniority = "Mid-level"
    if location is None and "austin" in joined:
        location = "Austin, Texas"
    if location is None and ("bangalore" in joined or "bengaluru" in joined):
        location = "Bangalore"
    if work_mode is None and "remote" in joined:
        work_mode = "Remote"
    currency = _detect_currency(" ".join(answers) + " " + (raw_request or ""))
    assumptions: list[str] = []
    if role is None and location is None and seniority is None:
        assumptions.append(
            "Clarifying answers were vague; proceeding with the original request wording "
            f"('{raw_request}') instead of inventing a discipline, seniority, or city."
        )
    country = infer_country_code(location) if location else None
    if country is None and previous is not None and previous.location:
        country = infer_country_code(previous.location)
    return IntakeUpdate(
        role=role,
        location=location,
        country_code=country,
        seniority=seniority,
        work_mode=work_mode,
        target_currency=currency,
        assumptions=assumptions,
    )


def _fallback_plan(intake: IntakeData) -> SearchPlan:
    return SearchPlan(
        title_variants=[intake.role],
        location=intake.location,
        country_code=(intake.country_code or infer_country_code(intake.location)).lower(),
        max_days_old=30,
        target_postings=50,
    )


_SYNONYM_GROUPS: tuple[set[str], ...] = (
    {"engineer", "developer", "programmer"},
    {"software", "frontend", "front-end", "backend", "back-end", "full-stack",
     "fullstack", "platform", "product", "web", "mobile"},
    {"data", "business", "bi", "analytics"},
    {"analyst", "analytics"},
    {"scientist", "science"},
    {"manager", "management"},
    {"designer", "design"},
    {"devops", "sre", "infrastructure"},
    {"qa", "quality", "tester", "test"},
)

_RELEVANCE_STOPWORDS = {"senior", "junior", "lead", "mid", "level", "entry", "principal", "staff"}


def _fallback_is_relevant(title: str, intake: IntakeData | None) -> bool:
    if intake is None or not intake.role:
        return True
    role_tokens = [t for t in _tokens(intake.role) if t not in _RELEVANCE_STOPWORDS]
    if not role_tokens:
        return True
    title_tokens = set(_tokens(title))
    matched = 0
    for token in role_tokens:
        if token in title_tokens:
            matched += 1
            continue
        for group in _SYNONYM_GROUPS:
            if token in group and group & title_tokens:
                matched += 1
                break
    needed = max(1, min(2, len(role_tokens)))
    return matched >= needed


def _fallback_extraction(posting: dict, intake: IntakeData | None) -> BatchExtraction:
    title = str(posting.get("title") or "")
    return BatchExtraction(
        posting_id=str(posting.get("posting_id") or posting.get("id") or ""),
        is_relevant=_fallback_is_relevant(title, intake),
        canonical_skills=extract_skills_from_text(f"{title} {posting.get('description') or ''}"),
        normalized_title=title.strip(),
    )


def _fallback_batch(postings: list[dict], intake: IntakeData | None) -> BatchResult:
    return BatchResult(postings=[_fallback_extraction(p, intake) for p in postings])


def _salary_band_text(compensation: dict | None) -> str:
    if not compensation:
        return "Not disclosed in fetched postings"
    currency = compensation.get("currency") or "USD"
    median = compensation.get("median")
    if median is None:
        return "Not disclosed in fetched postings"
    return (
        f"{currency} {median:,.0f} median annual salary "
        f"(p25 {compensation.get('p25', 0):,.0f} - p75 {compensation.get('p75', 0):,.0f}, "
        f"based on {compensation.get('count', 0)} disclosed postings)"
    )


def _fallback_brief(metrics: dict, intake: IntakeData | None) -> BriefCore:
    relevant = int(metrics.get("relevant_count") or 0)
    compensation = metrics.get("compensation")
    disclosed = int(metrics.get("disclosed_count") or 0)
    role = (intake.role if intake else None) or "the requested role"
    location = (intake.location if intake else None) or "the requested location"
    top_skills = [
        str(e.get("skill"))
        for e in (metrics.get("top_skills") or [])
        if isinstance(e, dict) and e.get("skill")
    ]
    insights = [
        Insight(
            title="Demand",
            detail=(
                f"{relevant} relevant postings were analysed for {role} roles in {location} "
                f"(of {metrics.get('total_fetched_deduped', 0)} fetched after deduplication)."
            ),
            confidence=confidence_for_count(relevant),
            posting_count=relevant,
        )
    ]
    if compensation:
        insights.append(
            Insight(
                title="Pay",
                detail=(
                    f"{disclosed} of {relevant} relevant postings disclosed salary "
                    f"(median {_salary_band_text(compensation)})."
                ),
                confidence=confidence_for_count(disclosed, kind="pay"),
                posting_count=disclosed,
            )
        )
    if relevant == 0:
        label: str = "Hard to fill"
        reason = "No relevant postings were found in the fetched set, so demand cannot be evidenced."
    elif relevant >= 30:
        label = "Favourable"
        reason = f"Demand looks favourable: {relevant} relevant postings were fetched for this search."
    elif relevant >= 10:
        label = "Competitive"
        reason = f"Demand looks competitive: {relevant} relevant postings were fetched for this search."
    else:
        label = "Hard to fill"
        reason = (
            f"Only {relevant} relevant postings were fetched, so the evidence base is thin "
            "and this role may be hard to fill from these sources."
        )
    return BriefCore(
        summary=(
            f"Market brief for {role} roles in {location}, based on {relevant} relevant "
            f"postings analysed from {metrics.get('total_fetched_deduped', 0)} fetched."
        ),
        insights=insights,
        recommendations=Recommendations(
            suggested_job_title=role,
            salary_band=_salary_band_text(compensation),
            top_skills=top_skills,
        ),
        hiring_outlook=HiringOutlook(label=label, reason=reason),  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _model_dump(obj: Any) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return {}


def _normalize_intake(intake: IntakeData, stored_currency: str | None) -> IntakeData:
    code = (intake.country_code or "").strip().lower()
    intake.country_code = code or infer_country_code(intake.location or "")
    if not intake.target_currency and stored_currency:
        intake.target_currency = stored_currency
    return intake


def _coerce_plan(plan: Any, intake: IntakeData | None) -> SearchPlan:
    fallback = _fallback_plan(intake) if intake is not None else SearchPlan(
        title_variants=["role"], location="", country_code="us"
    )
    data = _model_dump(plan) if plan is not None else {}
    variants_raw = data.get("title_variants") or fallback.title_variants
    variants: list[str] = []
    for variant in variants_raw:
        text = str(variant).strip()
        if text and text not in variants:
            variants.append(text)
    if not variants:
        variants = list(fallback.title_variants)

    def _pos_int(value: Any, default: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            return default
        return number if number > 0 else default

    return SearchPlan(
        title_variants=variants,
        location=str(data.get("location") or fallback.location),
        country_code=str(data.get("country_code") or fallback.country_code).strip().lower(),
        max_days_old=_pos_int(data.get("max_days_old"), fallback.max_days_old),
        target_postings=_pos_int(data.get("target_postings"), fallback.target_postings),
    )


def _normalize_answers(raw: Any, questions: list[str]) -> list[str]:
    if isinstance(raw, dict):
        if "answers" in raw:
            return _normalize_answers(raw.get("answers"), questions)
        answers = [str(raw.get(q) or raw.get(str(i)) or "") for i, q in enumerate(questions)]
        return answers
    if isinstance(raw, (list, tuple)):
        answers = [str(a) for a in raw]
    elif raw is None:
        answers = []
    else:
        answers = [str(raw)]
    if questions:
        answers = (answers + [""] * len(questions))[: len(questions)]
    return answers


def _merge_update(previous: IntakeData | None, update: IntakeUpdate) -> IntakeData:
    base = _model_dump(previous)
    role = update.role or str(base.get("role") or "")
    location = update.location or str(base.get("location") or "")
    return IntakeData(
        role=role or "unspecified role",
        location=location,
        country_code=(
            update.country_code
            or str(base.get("country_code") or "")
            or infer_country_code(location)
        ).strip().lower(),
        seniority=update.seniority or base.get("seniority"),
        work_mode=update.work_mode or base.get("work_mode"),
        target_currency=update.target_currency or base.get("target_currency"),
    )


def _default_search_fn(what, where, country_code, max_days_old, target_postings):
    settings = get_settings()
    return fetch_adzuna_postings(
        what,
        where,
        country_code=country_code,
        max_days_old=max_days_old,
        target_postings=target_postings,
        app_id=settings.adzuna_app_id,
        app_key=settings.adzuna_app_key,
    )


_ALLOWED_MSGPACK_MODULES = [
    IntakeData,
    IntakeAssessment,
    IntakeUpdate,
    SearchPlan,
    BatchExtraction,
    BatchResult,
    Insight,
    Recommendations,
    HiringOutlook,
    RunNotes,
    BriefCore,
    MarketBrief,
]


def _checkpoint_serde():
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)


def _default_checkpointer():
    serde = _checkpoint_serde()
    try:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        db = get_settings().checkpoint_db or "talent_scout.db"
        conn = sqlite3.connect(db, check_same_thread=False)
        return SqliteSaver(conn, serde=serde)
    except Exception:
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver(serde=serde)


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(*, llm_factory=None, tool_llm_factory=None, search_fn=None,
                checkpointer=None, store=None):
    """Build and compile the ScoutState graph.

    ``llm_factory(schema)`` must return an object with ``invoke(prompt: str)``.
    ``search_fn(what, where, country_code, max_days_old, target_postings)``
    returns a list of posting dicts or ``(postings, warnings)``.
    """
    if store is None:
        from langgraph.store.memory import InMemoryStore

        store = InMemoryStore()
    if checkpointer is None:
        checkpointer = _default_checkpointer()

    _llm_cache: dict[str, Any] = {}

    def _build_chat(provider: str, model_name: str | None, key: str):
        if provider in {"gemini", "google"}:
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=model_name, google_api_key=key)
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(model=model_name, api_key=key)
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=model_name, api_key=key)
        raise RuntimeError(f"Unsupported LLM provider '{provider}'")

    def _default_tool_llm():
        """Plain chat model for tool calling (no structured output binding)."""
        settings = get_settings()
        provider = (settings.llm_provider or "").strip().lower()
        model_name = settings.llm_model or DEFAULT_MODELS.get(provider)
        key = settings.api_key_for(provider)
        if not key:
            raise RuntimeError(f"No API key configured for LLM provider '{provider}'")
        return _build_chat(provider, model_name, key)

    def _default_llm_factory(schema):
        name = getattr(schema, "__name__", str(schema))
        if name in _llm_cache:
            return _llm_cache[name]
        settings = get_settings()
        provider = (settings.llm_provider or "").strip().lower()
        model_name = settings.llm_model or DEFAULT_MODELS.get(provider)
        key = settings.api_key_for(provider)
        if not key:
            raise RuntimeError(f"No API key configured for LLM provider '{provider}'")
        # Retry transient/malformed-output failures up to 3 attempts; if a
        # distinct fallback provider is configured AND keyed, delegate to it
        # rather than failing the run.
        runnable = _build_chat(provider, model_name, key).with_structured_output(schema)
        runnable = runnable.with_retry(stop_after_attempt=3)
        fallback_provider = (settings.fallback_provider or "").strip().lower()
        fallback_key = settings.api_key_for(fallback_provider) if fallback_provider else None
        fallback_model = settings.fallback_model or DEFAULT_MODELS.get(fallback_provider)
        if fallback_provider and fallback_provider != provider and fallback_key and fallback_model:
            try:
                fallback = _build_chat(
                    fallback_provider, fallback_model, fallback_key
                ).with_structured_output(schema)
                runnable = runnable.with_fallbacks([fallback])
            except Exception:
                pass  # a broken fallback must not break the primary model
        _llm_cache[name] = runnable
        return runnable

    def _structured(schema, prompt: str, fallback):
        """Invoke the configured LLM; fall back deterministically on any failure."""
        factory = llm_factory or tool_llm_factory or _default_llm_factory
        try:
            result = factory(schema).invoke(prompt)
            if isinstance(result, schema):
                return result, False
            if isinstance(result, dict):
                return schema.model_validate(result), False
            if isinstance(result, str):
                return schema.model_validate(json.loads(result)), False
            if hasattr(result, "model_dump"):
                return schema.model_validate(result.model_dump()), False
            raise TypeError(f"Unexpected LLM result type: {type(result)!r}")
        except Exception:
            return fallback(), True

    def _stored_currency(user_id: str | None) -> str | None:
        if store is None or not user_id:
            return None
        try:
            item = store.get(("preferences", user_id), "prefs")
        except Exception:
            return None
        value = getattr(item, "value", None)
        if value is None and isinstance(item, dict):
            value = item.get("value")
        if isinstance(value, dict):
            currency = value.get("currency") or value.get("target_currency")
            return str(currency) if currency else None
        return None

    def _save_currency(user_id: str | None, currency: str | None) -> None:
        if store is None or not user_id or not currency:
            return
        try:
            store.put(("preferences", user_id), "prefs", {"currency": currency})
        except Exception:
            pass

    def _tool_call_search(plan: SearchPlan, days: int) -> tuple[list[dict], list[str]]:
        """Let the model decide tool arguments via bind_tools; execute them.

        Returns ([], [warning]) whenever no tool-capable LLM is configured or
        the model emits no usable tool calls, so callers fall back to the
        deterministic search_fn path.
        """
        try:
            chat = tool_llm_factory() if tool_llm_factory else _default_tool_llm()
            try:
                bound = chat.bind_tools([search_jobs_adzuna], tool_choice="any")
            except (TypeError, ValueError, NotImplementedError):
                bound = chat.bind_tools([search_jobs_adzuna])
        except Exception as exc:
            return [], [f"Tool-calling LLM unavailable; using direct search fallback: {exc}"]
        variants = plan.title_variants or [plan.location]
        prompt = (
            "Search for job postings to gather market evidence. "
            f"Title variants: {variants}. Location: {plan.location}. "
            f"Country code: {plan.country_code}. max_days_old: {days}. "
            f"Target: {plan.target_postings} postings. "
            "Call search_jobs_adzuna once (or at most twice if variants differ significantly) "
            "with explicit what/where/country_code/max_days_old/target_postings/page arguments."
        )

        def _extract_calls(response: Any) -> list[Any]:
            raw_calls = getattr(response, "tool_calls", None)
            if raw_calls is None and isinstance(response, dict):
                raw_calls = response.get("tool_calls")
            usable: list[Any] = []
            for call in raw_calls or []:
                name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
                args = call.get("args") if isinstance(call, dict) else getattr(call, "args", None)
                if name in (None, "", "search_jobs_adzuna") and isinstance(args, dict):
                    usable.append(call)
            return usable

        try:
            response = bound.invoke(prompt)
            calls = _extract_calls(response)
            if not calls:
                retry_prompt = (
                    f"{prompt} You MUST call the search_jobs_adzuna tool now; "
                    "do not answer with plain text."
                )
                response = bound.invoke(retry_prompt)
                calls = _extract_calls(response)
        except Exception as exc:
            return [], [f"Tool-calling search failed; using direct search fallback: {exc}"]
        postings: list[dict] = []
        warnings: list[str] = []
        defaults = {
            "what": variants[0],
            "where": plan.location,
            "country_code": plan.country_code,
            "max_days_old": days,
            "target_postings": plan.target_postings,
            "page": 1,
            "results_per_page": 50,
        }
        for call in calls:
            args = call.get("args") if isinstance(call, dict) else getattr(call, "args", None)
            if not isinstance(args, dict):
                continue
            clean_args = {k: v for k, v in args.items() if v is not None}
            try:
                out = search_jobs_adzuna.invoke({**defaults, **clean_args})
            except Exception as exc:
                warnings.append(f"search_jobs_adzuna tool call failed: {exc}")
                continue
            try:
                payload = json.loads(out) if isinstance(out, str) else out
            except Exception:
                continue
            if isinstance(payload, dict):
                postings.extend(p for p in payload.get("postings") or [] if isinstance(p, dict))
                warnings.extend(str(w) for w in payload.get("warnings") or [])
                if payload.get("error"):
                    warnings.append(str(payload["error"]))
        if not calls:
            warnings.append(
                "LLM emitted no usable search_jobs_adzuna tool calls; "
                "using direct search fallback."
            )
        elif not postings and not warnings:
            warnings.append(
                "search_jobs_adzuna tool calls returned 0 postings; "
                "using direct search fallback."
            )
        return postings, warnings

    def _search_all(plan: SearchPlan, max_days_old: int | None = None) -> tuple[list[dict], list[str]]:
        days = int(max_days_old if max_days_old is not None else plan.max_days_old)
        raw: list[dict] = []
        warnings: list[str] = []
        # Real tool calling first (production path). Skipped entirely when a
        # search_fn is injected (offline/test mode); if the model path yields
        # too little, the deterministic loop below tops postings up.
        if search_fn is None:
            raw, warnings = _tool_call_search(plan, days)
            if len(raw) >= MIN_POSTINGS_THRESHOLD:
                return raw, warnings
        fn = search_fn or _default_search_fn
        for variant in plan.title_variants or [plan.location]:
            try:
                result = fn(
                    what=variant,
                    where=plan.location,
                    country_code=plan.country_code,
                    max_days_old=days,
                    target_postings=plan.target_postings,
                )
            except TypeError:
                try:
                    result = fn(variant, plan.location, plan.country_code, days,
                                 plan.target_postings)
                except Exception as exc:  # search failures become warnings, never crashes
                    warnings.append(f"Search failed for '{variant}': {exc}")
                    continue
            except Exception as exc:
                warnings.append(f"Search failed for '{variant}': {exc}")
                continue
            postings: Any = result
            result_warnings: Any = []
            if isinstance(result, tuple) and len(result) == 2:
                postings, result_warnings = result
            elif isinstance(result, dict):
                postings = result.get("postings") or []
                result_warnings = result.get("warnings") or []
            for posting in postings or []:
                if isinstance(posting, dict):
                    raw.append(posting)
            for warning in result_warnings or []:
                warnings.append(str(warning))
        return raw, warnings

    # -- nodes --------------------------------------------------------------

    def intake_node(state: ScoutState) -> dict:
        raw_request = str(state.get("raw_request") or "")
        user_id = state.get("user_id")
        stored = _stored_currency(user_id)
        prompt = intake_prompt(raw_request, stored)
        assessment, used_fallback = _structured(
            IntakeAssessment,
            prompt,
            lambda: _fallback_assessment(raw_request, stored),
        )
        intake = _normalize_intake(assessment.intake, stored)
        _save_currency(user_id, intake.target_currency)
        out: dict[str, Any] = {
            "intake": intake,
            "is_ambiguous": bool(assessment.is_ambiguous),
            "ambiguity_reasons": list(assessment.ambiguity_reasons or []),
            "clarifying_questions": list(assessment.clarifying_questions or []),
        }
        if used_fallback:
            out["assumptions"] = [
                "LLM intake unavailable; used deterministic fallback parsing of the request."
            ]
        return out

    def clarify_node(state: ScoutState) -> dict:
        questions = list(state.get("clarifying_questions") or [])
        reasons = list(state.get("ambiguity_reasons") or [])
        answers_raw = interrupt(
            {
                "type": "clarification",
                "questions": questions,
                "reasons": reasons,
                "ambiguity_reasons": reasons,
            }
        )
        answers = _normalize_answers(answers_raw, questions)
        rounds = int(state.get("clarification_rounds") or 0) + 1
        raw_request = str(state.get("raw_request") or "")
        previous = state.get("intake")
        prompt = clarification_update_prompt(raw_request, questions, answers)
        update, used_fallback = _structured(
            IntakeUpdate,
            prompt,
            lambda: _fallback_update(raw_request, questions, answers, previous),
        )
        merged = _normalize_intake(_merge_update(previous, update), None)
        _save_currency(state.get("user_id"), merged.target_currency)
        assumptions = list(update.assumptions or [])
        if used_fallback:
            assumptions.append(
                "LLM clarification update unavailable; used deterministic fallback parsing of the answers."
            )
        return {
            "intake": merged,
            "is_ambiguous": False,
            "ambiguity_reasons": [],
            "clarifying_questions": [],
            "clarification_qa": [
                {"question": q, "answer": a} for q, a in zip(questions, answers)
            ],
            "clarification_rounds": rounds,
            "assumptions": assumptions,
        }

    def plan_search_node(state: ScoutState) -> dict:
        intake = state.get("intake")
        prompt = search_plan_prompt(json.dumps(_model_dump(intake)))
        plan, used_fallback = _structured(
            SearchPlan,
            prompt,
            lambda: _fallback_plan(intake) if intake is not None else _coerce_plan(None, None),
        )
        out: dict[str, Any] = {"search_plan": _coerce_plan(plan, intake)}
        if used_fallback:
            out["assumptions"] = [
                "LLM search planning unavailable; used deterministic fallback plan from intake."
            ]
        return out

    def confirm_plan_node(state: ScoutState) -> dict:
        intake = state.get("intake")
        plan = _coerce_plan(state.get("search_plan"), intake)
        resume = interrupt(
            {
                "type": "plan_approval",
                "search_plan": plan.model_dump(),
                "intake": _model_dump(intake),
            }
        )
        edited = plan
        if isinstance(resume, dict):
            candidate = resume.get("search_plan") if isinstance(
                resume.get("search_plan"), dict
            ) else None
            if candidate is None and resume.get("action") != "approve":
                candidate = {
                    k: v for k, v in resume.items() if k not in {"action", "type"}
                }
            if candidate:
                merged = {**plan.model_dump(), **candidate}
                edited = _coerce_plan(merged, intake)
        return {"search_plan": edited}

    def fetch_node(state: ScoutState) -> dict:
        plan = _coerce_plan(state.get("search_plan"), state.get("intake"))
        new_raw, warnings = _search_all(plan)
        combined = list(state.get("raw_postings") or []) + new_raw
        return {
            "raw_postings": combined,
            "deduped_postings": dedupe_postings(combined),
            "api_warnings": warnings,
        }

    def broaden_node(state: ScoutState) -> dict:
        intake = state.get("intake")
        plan = _coerce_plan(state.get("search_plan"), intake)
        attempts = int(state.get("broaden_attempts") or 0) + 1
        base_days = int(plan.max_days_old or 30)
        new_days = base_days * (attempts + 1)
        widened = plan.model_copy(update={"max_days_old": new_days})
        new_raw, warnings = _search_all(widened, max_days_old=new_days)
        combined = list(state.get("raw_postings") or []) + new_raw
        return {
            "raw_postings": combined,
            "deduped_postings": dedupe_postings(combined),
            "broaden_attempts": attempts,
            "api_warnings": warnings,
            "assumptions": [
                f"Broadened search (attempt {attempts}/{MAX_BROADEN_ATTEMPTS}): "
                f"max_days_old increased {base_days} -> {new_days} after finding fewer "
                f"than {MIN_POSTINGS_THRESHOLD} postings."
            ],
        }

    def analyse_batch_node(state: ScoutState) -> dict:
        chunk = list(state.get("batch_postings") or [])
        if not chunk:
            return {"batch_analyses": []}
        intake = state.get("intake")
        prompt = batch_prompt(
            json.dumps(chunk, default=str),
            json.dumps(_model_dump(intake)),
        )
        result, _used_fallback = _structured(
            BatchResult,
            prompt,
            lambda: _fallback_batch(chunk, intake),
        )
        by_id = {str(e.posting_id): e for e in (result.postings or [])}
        final: list[BatchExtraction] = []
        for posting in chunk:
            pid = str(posting.get("posting_id") or posting.get("id") or "")
            extraction = by_id.get(pid)
            if extraction is None:
                extraction = _fallback_extraction(posting, intake)
            final.append(extraction)
        return {"batch_analyses": final}

    def aggregate_and_brief_node(state: ScoutState) -> dict:
        intake = state.get("intake")
        deduped = list(state.get("deduped_postings") or [])
        analyses = list(state.get("batch_analyses") or [])
        target_currency = (
            (intake.target_currency if intake else None)
            or default_currency_for_country(intake.country_code if intake else "")
        )
        metrics = aggregate_metrics(deduped, analyses, target_currency=target_currency)
        prompt = brief_prompt(
            json.dumps(metrics, default=str),
            json.dumps(_model_dump(intake)),
        )
        core, used_fallback = _structured(
            BriefCore,
            prompt,
            lambda: _fallback_brief(metrics, intake),
        )

        qa: list[dict[str, str]] = []
        for entry in state.get("clarification_qa") or []:
            if isinstance(entry, dict):
                qa.append({
                    "question": str(entry.get("question") or entry.get("q") or ""),
                    "answer": str(entry.get("answer") or entry.get("a") or ""),
                })
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                qa.append({"question": str(entry[0]), "answer": str(entry[1])})

        limitations = list(state.get("assumptions") or [])
        for warning in state.get("api_warnings") or []:
            limitations.append(f"API warning: {warning}")
        if used_fallback:
            limitations.append(
                "LLM brief unavailable; deterministic fallback brief generated from computed metrics."
            )
        limitations.append(
            "Currency conversion uses static FX approximations, not live exchange rates."
        )
        limitations.append(
            "Adzuna postings carry no reliable salary period; salaries are treated as "
            "annual unless a period is present."
        )
        thresholds = CONFIDENCE_THRESHOLDS
        run_notes = RunNotes(
            clarification_qa=qa,
            postings_fetched=int(metrics.get("total_fetched_deduped") or 0),
            postings_analysed=len(analyses) if analyses else len(deduped),
            broaden_attempts=int(state.get("broaden_attempts") or 0),
            confidence_thresholds_used=(
                f"high_postings={thresholds['high_postings']}, "
                f"medium_postings={thresholds['medium_postings']}, "
                f"high_pay={thresholds['high_pay']}, medium_pay={thresholds['medium_pay']}"
            ),
            assumptions_and_limitations=limitations,
        )
        insights = list(core.insights or [])
        for insight in insights:
            title_l = (insight.title or "").lower()
            kind = "pay" if ("pay" in title_l or "salary" in title_l or "comp" in title_l) else "postings"
            insight.confidence = confidence_for_count(int(insight.posting_count or 0), kind=kind)  # type: ignore[assignment]
        brief = MarketBrief(
            summary=core.summary,
            insights=insights,
            recommendations=core.recommendations,
            hiring_outlook=core.hiring_outlook,
            run_notes=run_notes,
        )
        return {"aggregated_metrics": metrics, "market_brief": brief}

    # -- wiring -------------------------------------------------------------

    builder = StateGraph(ScoutState)
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("confirm_plan", confirm_plan_node)
    builder.add_node("fetch", fetch_node)
    builder.add_node("broaden", broaden_node)
    builder.add_node("analyse_batch", analyse_batch_node)
    builder.add_node("aggregate_and_brief", aggregate_and_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"confirm_plan": "confirm_plan", "fetch": "fetch"},
    )
    builder.add_edge("confirm_plan", "fetch")
    fetch_routes = {
        "broaden": "broaden",
        "analyse_batch": "analyse_batch",
        "aggregate_and_brief": "aggregate_and_brief",
    }
    builder.add_conditional_edges("fetch", route_after_fetch, fetch_routes)
    builder.add_conditional_edges("broaden", route_after_fetch, fetch_routes)
    builder.add_edge("analyse_batch", "aggregate_and_brief")
    builder.add_edge("aggregate_and_brief", END)

    return builder.compile(checkpointer=checkpointer, store=store)


__all__ = ["ScoutState", "build_graph", "route_after_fetch", "route_after_intake", "route_after_plan"]
