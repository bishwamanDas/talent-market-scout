"""Graph end-to-end tests with a deterministic fake structured LLM.

The fake dispatches on schema name and parses the single-line landmarks
(REQUEST:, INTAKE_JSON:, POSTINGS_JSON:, METRICS_JSON:) the prompt builders
embed, so no real LLM or network is involved.
"""

import json
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from talent_scout.analytics import confidence_for_count, extract_skills_from_text
from talent_scout.graph import build_graph
from talent_scout.schemas import (
    BatchExtraction,
    BatchResult,
    BriefCore,
    HiringOutlook,
    Insight,
    IntakeAssessment,
    IntakeData,
    IntakeUpdate,
    Recommendations,
    SearchPlan,
)


# ---------------------------------------------------------------------------
# Prompt parsing helpers for the fake LLM
# ---------------------------------------------------------------------------

def _extract_json_after(prompt: str, landmark: str):
    """Parse the balanced JSON value following ``landmark`` (last occurrence)."""
    idx = prompt.rfind(landmark)
    if idx < 0:
        return None
    rest = prompt[idx + len(landmark):]
    start = next((i for i, ch in enumerate(rest) if ch in "{["), None)
    if start is None:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(rest)):
        ch = rest[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(rest[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _request_line(prompt: str) -> str:
    match = re.search(r"(?m)^REQUEST:\s*(.*)$", prompt)
    return match.group(1).strip() if match else prompt


def _answer_lines(prompt: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"(?m)^\s*A:\s*(.*)$", prompt)]


def _salary_band(compensation) -> str:
    if not compensation or compensation.get("median") is None:
        return "Not disclosed in fetched postings"
    return (
        f"{compensation.get('currency') or 'USD'} {compensation['median']:,.0f} median annual salary "
        f"(p25 {compensation.get('p25', 0):,.0f} - p75 {compensation.get('p75', 0):,.0f})"
    )


class FakeStructuredLLM:
    """Structured-LLM stand-in: invoke(prompt) -> instance of the schema."""

    def __init__(self, schema):
        self.schema = schema

    def invoke(self, prompt):
        if not isinstance(prompt, str):
            prompt = str(prompt)
        handler = getattr(self, f"_for_{self.schema.__name__}", None)
        if handler is None:
            raise AssertionError(f"FakeStructuredLLM: unexpected schema {self.schema.__name__}")
        return handler(prompt)

    # -- schema handlers -----------------------------------------------------

    def _for_IntakeAssessment(self, prompt):
        request = _request_line(prompt)
        low = request.lower()
        currency = "EUR" if "EUR" in request else None
        seniority = None
        if "senior" in low:
            seniority = "Senior"
        elif "mid" in low:
            seniority = "Mid-level"

        ambiguous = False
        reasons: list[str] = []
        questions: list[str] = []
        if "data analyst" in low:
            role = "Data Analyst"
            location = "Bangalore" if "bangalore" in low or "bengaluru" in low else request.split(",", 1)[-1].strip()
        elif "software engineer" in low:
            role = "Software Engineer"
            location = "Austin, Texas" if ("austin" in low or "texas" in low) else request.split(",", 1)[-1].strip()
        elif "engineer" in low:
            role = "Engineer"
            location = request.split(",", 1)[-1].strip() or "Texas"
            ambiguous = True
            reasons = [
                "Role 'Engineer' does not say which discipline to search for.",
                "Seniority level was not specified.",
                f"Location '{location}' is a state, not a city.",
            ]
            questions = [
                "What specific role title should I search for?",
                "What seniority level is expected?",
                "Which city location should I focus on?",
            ]
        else:
            parts = [p.strip() for p in request.split(",") if p.strip()]
            role = parts[0] if parts else request
            location = ", ".join(parts[1:]) if len(parts) > 1 else ""
            ambiguous = not location
            if ambiguous:
                reasons = ["No location was specified."]
                questions = ["Which city location should I focus on?"]

        country = "in" if ("bangalore" in low or "bengaluru" in low) else "us"
        return IntakeAssessment(
            intake=IntakeData(
                role=role,
                location=location,
                country_code=country,
                seniority=seniority,
                work_mode=None,
                target_currency=currency,
            ),
            is_ambiguous=ambiguous,
            ambiguity_reasons=reasons,
            clarifying_questions=questions,
        )

    def _for_IntakeUpdate(self, prompt):
        answers = _answer_lines(prompt)
        joined = " ".join(answers).lower()
        request = _request_line(prompt)
        role = None
        if "software" in joined:
            role = "Software Engineer"
        elif "data analyst" in joined:
            role = "Data Analyst"
        location = None
        if "austin" in joined:
            location = "Austin, Texas"
        elif "bangalore" in joined or "bengaluru" in joined:
            location = "Bangalore"
        seniority = None
        if "mid" in joined:
            seniority = "Mid-level"
        elif "senior" in joined:
            seniority = "Senior"
        country = None
        if location == "Bangalore":
            country = "in"
        elif location:
            country = "us"
        currency = "EUR" if ("EUR" in request or "EUR" in " ".join(answers)) else None
        return IntakeUpdate(
            role=role,
            location=location,
            country_code=country,
            seniority=seniority,
            work_mode=None,
            target_currency=currency,
            assumptions=[] if role else ["Answers were vague; kept the original wording."],
        )

    def _for_SearchPlan(self, prompt):
        intake = _extract_json_after(prompt, "INTAKE_JSON:") or {}
        role = str(intake.get("role") or "Role").strip()
        variants = []
        for candidate in (role, role + " ", role):
            text = candidate.strip()
            if text and text not in variants:
                variants.append(text)
        return SearchPlan(
            title_variants=variants or [role],
            location=str(intake.get("location") or ""),
            country_code=str(intake.get("country_code") or "us").lower(),
            max_days_old=30,
            target_postings=80,
        )

    def _for_BatchResult(self, prompt):
        postings = _extract_json_after(prompt, "POSTINGS_JSON:") or []
        extractions = []
        for posting in postings:
            if not isinstance(posting, dict):
                continue
            pid = str(posting.get("posting_id") or posting.get("id") or "")
            title = str(posting.get("title") or "")
            extractions.append(
                BatchExtraction(
                    posting_id=pid,
                    is_relevant=True,
                    canonical_skills=extract_skills_from_text(
                        f"{title} {posting.get('description') or ''}"
                    ),
                    normalized_title=title.strip(),
                )
            )
        return BatchResult(postings=extractions)

    def _for_BriefCore(self, prompt):
        metrics = _extract_json_after(prompt, "METRICS_JSON:") or {}
        intake = _extract_json_after(prompt, "INTAKE_JSON:") or {}
        role = str(intake.get("role") or "Requested role")
        relevant = int(metrics.get("relevant_count") or 0)
        disclosed = int(metrics.get("disclosed_count") or 0)
        compensation = metrics.get("compensation")
        insights = [
            Insight(
                title="Demand",
                detail=f"{relevant} relevant postings analysed for this search.",
                confidence=confidence_for_count(relevant),
                posting_count=relevant,
            )
        ]
        if compensation:
            insights.append(
                Insight(
                    title="Pay",
                    detail=(
                        f"{disclosed} postings disclosed salary; median "
                        f"{compensation.get('currency') or 'USD'} "
                        f"{compensation.get('median', 0):,.0f}."
                    ),
                    confidence=confidence_for_count(disclosed, kind="pay"),
                    posting_count=disclosed,
                )
            )
        top_skills = [
            str(e.get("skill"))
            for e in (metrics.get("top_skills") or [])
            if isinstance(e, dict) and e.get("skill")
        ]
        return BriefCore(
            summary=f"Brief for {role}: {relevant} relevant postings analysed.",
            insights=insights,
            recommendations=Recommendations(
                suggested_job_title=role,
                salary_band=_salary_band(compensation),
                top_skills=top_skills,
            ),
            hiring_outlook=HiringOutlook(
                label="Competitive",
                reason="Competitive demand in the fetched postings.",
            ),
        )


def fake_factory(schema):
    return FakeStructuredLLM(schema)


# ---------------------------------------------------------------------------
# Search helpers / fixtures
# ---------------------------------------------------------------------------

def make_postings(n, location, title, skills_text="Python SQL", prefix="p",
                  salary_min=90000, salary_max=110000, currency="USD"):
    postings = []
    for i in range(n):
        pid = f"{prefix}-{i}"
        postings.append({
            "posting_id": pid,
            "id": pid,
            "title": title,
            "company": "Example Co",
            "location": location,
            "description": f"{title} role. Skills: {skills_text}. Based in {location}.",
            "salary_min": salary_min,
            "salary_max": salary_max,
            "salary_currency": currency,
            "currency": currency,
            "salary_period": "annual",
            "period": "annual",
            "created": "2026-11-30T09:00:00Z",
            "redirect_url": f"https://example.com/jobs/{pid}",
            "category": "Software",
        })
    return postings


def default_search(what, where, country_code, max_days_old, target_postings):
    if "bangalore" in (where or "").lower() or str(country_code).lower() == "in":
        count = min(int(target_postings or 12), 12)
        return make_postings(
            count, "Bangalore, India", "Data Analyst",
            skills_text="SQL Excel Python Tableau Power BI",
            prefix="analyst", salary_min=700000, salary_max=1000000, currency="INR",
        )
    count = min(int(target_postings or 12), 12)
    return make_postings(
        count, "Austin, Texas", "Software Engineer",
        skills_text="JavaScript React.js PostgreSQL Python",
        prefix="engineer",
    )


def initial_state(request, user_id="test-user", confirm_plan=False):
    return {
        "raw_request": request,
        "user_id": user_id,
        "confirm_plan": confirm_plan,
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


def config_for(label):
    return {"configurable": {"thread_id": f"{label}-{uuid.uuid4().hex[:10]}"}}


def interrupt_payload(result):
    interrupts = result.get("__interrupt__") or []
    assert interrupts, "expected an interrupt payload"
    first = interrupts[0]
    return getattr(first, "value", first)


def make_graph(search_fn=None, store=None):
    return build_graph(
        llm_factory=fake_factory,
        search_fn=search_fn or default_search,
        checkpointer=InMemorySaver(),
        store=store or InMemoryStore(),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_clear_request_completes_without_interrupt():
    graph = make_graph()
    result = graph.invoke(
        initial_state("Data Analyst, Bangalore"), config_for("clear")
    )
    assert not result.get("__interrupt__")
    assert result.get("clarification_qa") == []
    brief = result.get("market_brief")
    assert brief is not None
    assert brief.summary
    assert brief.insights[0].posting_count > 0


def test_ambiguous_request_interrupts_then_resumes():
    graph = make_graph()
    config = config_for("ambiguous")
    result = graph.invoke(initial_state("Engineer, Texas"), config)

    payload = interrupt_payload(result)
    assert payload["type"] == "clarification"
    questions = payload.get("questions") or payload.get("clarifying_questions")
    assert len(questions) == 3

    result = graph.invoke(
        Command(resume=["Software engineer", "Mid-level", "Austin, Texas"]), config
    )
    assert not result.get("__interrupt__")
    assert len(result.get("clarification_qa") or []) == 3
    assert result.get("market_brief") is not None
    assert result["intake"].role == "Software Engineer"
    assert result["intake"].location == "Austin, Texas"


def test_vague_answers_complete_without_second_interrupt():
    graph = make_graph()
    config = config_for("vague")
    result = graph.invoke(initial_state("Engineer, Texas"), config)
    assert interrupt_payload(result)["type"] == "clarification"

    result = graph.invoke(
        Command(resume=["any", "up to you", "whatever"]), config
    )
    assert not result.get("__interrupt__")
    assert result.get("clarification_rounds") == 1
    assert result.get("market_brief") is not None


def test_confirm_plan_interrupt_and_edited_target_is_respected():
    targets = []

    def recording_search(what, where, country_code, max_days_old, target_postings):
        targets.append(target_postings)
        count = min(int(target_postings or 5), 5)
        return make_postings(
            count, "Bangalore, India", "Data Analyst",
            skills_text="SQL Excel Python Tableau Power BI",
            prefix="confirm", salary_min=700000, salary_max=1000000, currency="INR",
        )

    graph = make_graph(search_fn=recording_search)
    config = config_for("confirm")
    result = graph.invoke(
        initial_state("Data Analyst, Bangalore", confirm_plan=True), config
    )
    payload = interrupt_payload(result)
    assert payload["type"] == "plan_approval"

    edited = dict(payload.get("search_plan") or {})
    edited["target_postings"] = 5
    result = graph.invoke(Command(resume={"search_plan": edited}), config)

    assert not result.get("__interrupt__")
    assert result.get("market_brief") is not None
    assert targets, "search_fn was never called"
    assert targets[0] == 5
    assert 80 not in targets


def test_broaden_when_initial_fetch_is_thin():
    def broadening_search(what, where, country_code, max_days_old, target_postings):
        count = 3 if int(max_days_old) <= 30 else 12
        return make_postings(
            count, "Bangalore, India", "Data Analyst",
            skills_text="SQL Excel Python Tableau Power BI",
            prefix="broaden", salary_min=700000, salary_max=1000000, currency="INR",
        )

    graph = make_graph(search_fn=broadening_search)
    result = graph.invoke(
        initial_state("Data Analyst, Bangalore"), config_for("broaden")
    )
    assert result.get("market_brief") is not None
    assert int(result.get("broaden_attempts") or 0) >= 1
    assert result["aggregated_metrics"]["relevant_count"] >= 10


def test_more_than_200_postings_are_all_analysed():
    def big_search(what, where, country_code, max_days_old, target_postings):
        return make_postings(
            210, "Austin, Texas", "Software Engineer",
            skills_text="JavaScript React.js PostgreSQL Python",
            prefix="big",
        )

    graph = make_graph(search_fn=big_search)
    result = graph.invoke(
        initial_state("Software Engineer, Austin, Texas"), config_for("big")
    )
    assert result.get("market_brief") is not None
    assert len(result.get("batch_analyses") or []) == 210
    assert result["aggregated_metrics"]["relevant_count"] == 210


def test_zero_postings_still_produces_a_brief():
    def empty_search(what, where, country_code, max_days_old, target_postings):
        return []

    graph = make_graph(search_fn=empty_search)
    result = graph.invoke(
        initial_state("Data Analyst, Bangalore"), config_for("zero")
    )
    brief = result.get("market_brief")
    assert brief is not None
    assert brief.insights[0].posting_count == 0
    assert result.get("broaden_attempts") == 2


def test_store_remembers_currency_across_threads():
    store = InMemoryStore()
    graph = make_graph(store=store)
    user_id = "store-user"

    config1 = config_for("store-run1")
    result1 = graph.invoke(
        initial_state("Data Analyst, Bangalore (report salaries in EUR)", user_id=user_id),
        config1,
    )
    assert result1.get("market_brief") is not None

    item = store.get(("preferences", user_id), "prefs")
    assert item is not None
    value = getattr(item, "value", item)
    assert (value.get("currency") or value.get("target_currency")) == "EUR"

    config2 = config_for("store-run2")
    result2 = graph.invoke(
        initial_state("Data Analyst, Bangalore", user_id=user_id), config2
    )
    assert result2.get("market_brief") is not None

    state = graph.get_state(config2)
    intake = state.values["intake"]
    currency = intake.target_currency if hasattr(intake, "target_currency") else intake.get("target_currency")
    assert currency == "EUR"


# ---------------------------------------------------------------------------
# Real tool-calling path (bind_tools) and default LLM retry/fallback wiring
# ---------------------------------------------------------------------------

def test_fetch_uses_bind_tools_and_executes_search_tool(monkeypatch):
    import talent_scout.graph as graph_module

    calls = []

    class FakeTool:
        def invoke(self, args):
            calls.append(dict(args))
            return json.dumps({
                "postings": make_postings(
                    12, "Bangalore, India", "Data Analyst",
                    skills_text="SQL Excel Python Tableau Power BI",
                    prefix="toolanalyst", salary_min=700000,
                    salary_max=1000000, currency="INR",
                ),
                "warnings": [],
                "error": None,
            })

    fake_tool = FakeTool()
    monkeypatch.setattr(graph_module, "search_jobs_adzuna", fake_tool)

    class FakeResponse:
        tool_calls = [{
            "name": "search_jobs_adzuna",
            "args": {
                "what": "Data Analyst", "where": "Bangalore, India",
                "country_code": "in", "max_days_old": 30,
                "target_postings": 12, "page": 1, "results_per_page": 50,
            },
        }]

    class FakeToolChat:
        def __init__(self):
            self.bound_tools = None
            self.prompts = []

        def bind_tools(self, tools):
            self.bound_tools = list(tools)
            return self

        def invoke(self, prompt):
            self.prompts.append(prompt)
            return FakeResponse()

    chat = FakeToolChat()
    graph = build_graph(
        llm_factory=fake_factory,
        tool_llm_factory=lambda: chat,
        search_fn=None,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    result = graph.invoke(
        initial_state("Data Analyst, Bangalore"), config_for("toolcall")
    )
    assert chat.bound_tools == [fake_tool]
    assert chat.prompts and "search_jobs_adzuna" in chat.prompts[0]
    assert calls and calls[0]["what"] == "Data Analyst"
    assert calls[0]["country_code"] == "in"
    assert result.get("market_brief") is not None
    assert result["aggregated_metrics"]["relevant_count"] == 12


def test_default_llm_factory_retries_then_falls_back(monkeypatch):
    import types

    import talent_scout.graph as graph_module

    primary_attempts = []
    fallback_calls = []

    class _Retry:
        def __init__(self, inner, attempts):
            self.inner, self.attempts = inner, attempts

        def invoke(self, prompt):
            last = None
            for _ in range(self.attempts):
                try:
                    return self.inner.invoke(prompt)
                except Exception as exc:  # noqa: BLE001 - test double
                    last = exc
            raise last

        def with_fallbacks(self, fallbacks):
            return _Fallback(self, fallbacks[0])

    class _Fallback:
        def __init__(self, primary, fallback):
            self.primary, self.fallback = primary, fallback

        def invoke(self, prompt):
            try:
                return self.primary.invoke(prompt)
            except Exception:  # noqa: BLE001 - test double mirrors LangChain
                return self.fallback.invoke(prompt)

    class _PrimaryRunnable:
        def invoke(self, prompt):
            primary_attempts.append(prompt)
            raise RuntimeError("primary unavailable")

        def with_retry(self, stop_after_attempt=1):
            return _Retry(self, stop_after_attempt)

    def _fallback_result(schema):
        fallback_calls.append(schema.__name__)
        if schema.__name__ == "IntakeAssessment":
            return IntakeAssessment(
                intake=IntakeData(
                    role="Fallback-Sourced Analyst", location="Bangalore",
                    country_code="in",
                ),
                is_ambiguous=False,
            )
        if schema.__name__ == "SearchPlan":
            return SearchPlan(
                title_variants=["Data Analyst"], location="Bangalore",
                country_code="in", max_days_old=30, target_postings=12,
            )
        if schema.__name__ == "BatchResult":
            return BatchResult(postings=[])
        return BriefCore(
            summary="Fallback provider brief.",
            insights=[Insight(
                title="Demand", detail="Fallback insight.",
                confidence="Low", posting_count=1,
            )],
            recommendations=Recommendations(
                suggested_job_title="Data Analyst",
                salary_band="Not disclosed in fetched postings",
            ),
            hiring_outlook=HiringOutlook(label="Competitive", reason="Fallback."),
        )

    class _FallbackRunnable:
        def __init__(self, schema):
            self.schema = schema

        def invoke(self, prompt):
            return _fallback_result(self.schema)

    class _FakeChat:
        _primary = True

        def __init__(self, model=None, **kwargs):
            self.model = model

        def with_structured_output(self, schema):
            if self._primary:
                return _PrimaryRunnable()
            return _FallbackRunnable(schema)

    class _FakePrimaryChat(_FakeChat):
        _primary = True

    class _FakeFallbackChat(_FakeChat):
        _primary = False

    monkeypatch.setitem(
        sys.modules, "langchain_openai",
        types.SimpleNamespace(ChatOpenAI=_FakePrimaryChat),
    )
    monkeypatch.setitem(
        sys.modules, "langchain_anthropic",
        types.SimpleNamespace(ChatAnthropic=_FakeFallbackChat),
    )
    settings = types.SimpleNamespace(
        llm_provider="openai", llm_model="gpt-test",
        fallback_provider="anthropic", fallback_model="claude-test",
        adzuna_app_id=None, adzuna_app_key=None,
        checkpoint_db="talent_scout.db",
        api_key_for=lambda provider: "test-key",
    )
    monkeypatch.setattr(graph_module, "get_settings", lambda: settings)

    graph = build_graph(
        search_fn=default_search,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    result = graph.invoke(
        initial_state("Data Analyst, Bangalore"), config_for("retryfallback")
    )
    assert len(primary_attempts) >= 3  # with_retry(stop_after_attempt=3) ran
    assert fallback_calls  # with_fallbacks delegated to the fallback provider
    assert result["intake"].role == "Fallback-Sourced Analyst"
    assert not any(
        "LLM intake unavailable" in a for a in (result.get("assumptions") or [])
    )
    assert result.get("market_brief") is not None


def test_tool_call_sets_tool_choice_and_retries_once_on_empty_calls(monkeypatch):
    import talent_scout.graph as graph_module

    calls = []

    class FakeTool:
        def invoke(self, args):
            calls.append(dict(args))
            return json.dumps({
                "postings": make_postings(
                    12, "Bangalore, India", "Data Analyst",
                    skills_text="SQL Excel Python Tableau Power BI",
                    prefix="retrytool", salary_min=700000,
                    salary_max=1000000, currency="INR",
                ),
                "warnings": [],
                "error": None,
            })

    monkeypatch.setattr(graph_module, "search_jobs_adzuna", FakeTool())

    class EmptyResponse:
        tool_calls = []

    class ValidResponse:
        tool_calls = [{
            "name": "search_jobs_adzuna",
            "args": {
                "what": "Data Analyst", "where": "Bangalore",
                "country_code": "in", "max_days_old": 30,
                "target_postings": 12, "page": 1, "results_per_page": 50,
            },
        }]

    class RetryToolChat:
        def __init__(self):
            self.tool_choice = None
            self.prompts = []

        def bind_tools(self, tools, *, tool_choice=None):
            self.tool_choice = tool_choice
            return self

        def invoke(self, prompt):
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                return EmptyResponse()
            return ValidResponse()

    chat = RetryToolChat()
    graph = build_graph(
        llm_factory=fake_factory,
        tool_llm_factory=lambda: chat,
        search_fn=None,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    result = graph.invoke(
        initial_state("Data Analyst, Bangalore"), config_for("toolretry")
    )
    assert chat.tool_choice == "any"
    assert len(chat.prompts) == 2
    assert len(calls) == 1
    brief = result.get("market_brief")
    assert brief is not None
    assert not any(
        "LLM emitted no usable search_jobs_adzuna tool calls" in note
        for note in brief.run_notes.assumptions_and_limitations
    )


def test_tool_call_falls_back_when_retry_also_returns_no_calls(monkeypatch):
    import talent_scout.graph as graph_module

    class EmptyChat:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools, *, tool_choice=None):
            return self

        def invoke(self, prompt):
            self.calls += 1
            return {"tool_calls": []}

    monkeypatch.setattr(
        graph_module,
        "_default_search_fn",
        lambda what, where, country_code, max_days_old, target_postings: (
            make_postings(
                10, "Bangalore, India", "Data Analyst",
                prefix="fallback", salary_min=600000, salary_max=900000, currency="INR",
            ),
            [],
        ),
    )

    chat = EmptyChat()
    graph = build_graph(
        llm_factory=fake_factory,
        tool_llm_factory=lambda: chat,
        search_fn=None,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    result = graph.invoke(
        initial_state("Data Analyst, Bangalore"), config_for("toolempty")
    )
    assert chat.calls == 2
    brief = result.get("market_brief")
    assert brief is not None
    assert any(
        "LLM emitted no usable search_jobs_adzuna tool calls" in note
        for note in brief.run_notes.assumptions_and_limitations
    )


def test_sqlite_checkpointer_deserializes_schemas_without_warnings(tmp_path, monkeypatch, caplog):
    import logging
    import types

    import talent_scout.graph as graph_module

    db_path = tmp_path / "test_checkpoints.db"
    settings = types.SimpleNamespace(
        llm_provider="gemini", llm_model=None,
        fallback_provider=None, fallback_model=None,
        adzuna_app_id=None, adzuna_app_key=None,
        checkpoint_db=str(db_path),
        api_key_for=lambda provider: None,
    )
    monkeypatch.setattr(graph_module, "get_settings", lambda: settings)

    graph = build_graph(
        llm_factory=fake_factory,
        search_fn=default_search,
        store=InMemoryStore(),
    )
    try:
        allowed = graph.checkpointer.serde._allowed_msgpack_modules
        assert isinstance(allowed, set)
        assert ("talent_scout.schemas", "IntakeData") in allowed
        assert ("talent_scout.schemas", "MarketBrief") in allowed

        config = config_for("sqlite-serde")
        with caplog.at_level(logging.WARNING, logger="langgraph.checkpoint.serde.jsonplus"):
            result = graph.invoke(initial_state("Engineer, Texas"), config)
            assert interrupt_payload(result)["type"] == "clarification"
            result = graph.invoke(
                Command(resume=["Software engineer", "Mid-level", "Austin, Texas"]), config
            )

        assert result.get("market_brief") is not None
        assert isinstance(result["intake"], IntakeData)
        assert not [
            rec.getMessage()
            for rec in caplog.records
            if "unregistered type" in rec.getMessage() or "Blocked deserialization" in rec.getMessage()
        ]
    finally:
        graph.checkpointer.conn.close()


def test_tool_call_handles_none_args_wrong_tool_name_and_tool_choice_valueerror(monkeypatch):
    import types

    import talent_scout.tools.adzuna as adzuna_module

    monkeypatch.setattr(
        adzuna_module,
        "get_settings",
        lambda: types.SimpleNamespace(adzuna_app_id="id", adzuna_app_key="key"),
    )
    monkeypatch.setattr(
        adzuna_module,
        "_fetch_page",
        lambda country_code, what, where, page, max_days_old, results_per_page=50, **kw: (
            make_postings(
                12, where, what,
                skills_text="SQL Excel Python",
                prefix="realtool", salary_min=700000,
                salary_max=1000000, currency="INR",
            ),
            [],
        ),
    )

    class WrongToolResponse:
        tool_calls = [{"name": "other_tool", "args": {"what": "ignored"}}]

    class PartialNoneResponse:
        tool_calls = [{
            "name": "search_jobs_adzuna",
            "args": {
                "what": "Data Analyst",
                "where": None,
                "country_code": None,
                "max_days_old": None,
                "target_postings": 12,
            },
        }]

    class StrictBindChat:
        def __init__(self):
            self.bind_calls = []
            self.prompts = []

        def bind_tools(self, tools, **kwargs):
            self.bind_calls.append(dict(kwargs))
            if kwargs.get("tool_choice") == "any":
                raise ValueError("tool_choice=any unsupported")
            return self

        def invoke(self, prompt):
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                return WrongToolResponse()
            return PartialNoneResponse()

    chat = StrictBindChat()
    graph = build_graph(
        llm_factory=fake_factory,
        tool_llm_factory=lambda: chat,
        search_fn=None,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    result = graph.invoke(
        initial_state("Data Analyst, Bangalore"), config_for("toolnone")
    )
    assert chat.bind_calls == [{"tool_choice": "any"}, {}]
    assert len(chat.prompts) == 2
    brief = result.get("market_brief")
    assert brief is not None
    assert result["aggregated_metrics"]["relevant_count"] == 12
    assert not any(
        "search_jobs_adzuna tool call failed" in note or "no usable" in note
        for note in brief.run_notes.assumptions_and_limitations
    )


def test_brief_prompt_instructs_clean_currency_and_percentage_formatting():
    from talent_scout.prompts import brief_prompt

    prompt = brief_prompt('{"relevant_count": 10}', '{"role": "Data Analyst"}')
    assert "comma-separated whole units" in prompt
    assert "no trailing '.0'" in prompt
    assert "12.2%" in prompt

