# Talent Market Scout

Talent Market Scout turns a one-line hiring question — *"Data Analyst, Bangalore"* — into a sourced market brief: how much demand there is, what employers are hiring, which skills recur, and what salary band the fetched postings actually disclose. It asks a clarifying question instead of guessing when a request is too vague to search, shows you the search plan before spending API calls when you ask it to, and computes every number in Python so the brief can be traced back to the postings it came from.

## Architecture

The workflow is a LangGraph state machine (`src/talent_scout/graph.py`, state type `ScoutState` in the same module). Structured-output LLM calls handle only language tasks — parsing intake, judging posting relevance and extracting skills, and narrating the final brief. Counting, salary statistics, currency conversion, and confidence labels are deterministic functions in `src/talent_scout/analytics.py`.

```mermaid
flowchart TD
    START([START]) --> intake["intake<br/>parse request, read Store preferences"]
    intake --> route1{"route_after_intake<br/>ambiguous?"}
    route1 -- yes, first round --> clarify["clarify<br/>interrupt: clarification"]
    clarify -- "Command(resume=answers)" --> plan["plan_search"]
    route1 -- no --> plan
    plan --> route2{"route_after_plan<br/>confirm_plan?"}
    route2 -- yes --> confirm["confirm_plan<br/>interrupt: plan_approval"]
    confirm -- "Command(resume=edited plan)" --> fetch["fetch<br/>bind_tools -> search_jobs_adzuna"]
    route2 -- no --> fetch
    fetch --> route3{"route_after_fetch<br/>fewer than 10 postings?"}
    route3 -- yes, attempts left --> broaden["broaden<br/>widen max_days_old, fetch again"]
    broaden --> route3
    route3 -- no --> send["Send fan-out<br/>batches of 25 postings"]
    send --> analyse["analyse_batch (parallel)<br/>relevance + skills per posting"]
    analyse --> brief["aggregate_and_brief<br/>deterministic metrics, then BriefCore LLM"]
    brief --> END([END])
    store[("LangGraph Store<br/>preferences / user_id / prefs")] -.-> intake
    store -.-> clarify
    adzuna[("Adzuna API<br/>fetch_adzuna_postings")] --> fetch
    analytics[("analytics.py<br/>dedupe, FX, annualise, percentiles")] --> brief
```

ASCII fallback (same flow, left to right):

```
START -> intake -> [ambiguous?] -> clarify (interrupt) --resume--> plan_search
                   | no                                              |
                   +-------------------------------------------------+
plan_search -> [confirm_plan?] -> confirm_plan (interrupt) --resume--> fetch
fetch -> [deduped < 10 and attempts < 2?] -> broaden (wider window) -> fetch again
       -> Send batches of 25 -> analyse_batch (parallel) -> aggregate_and_brief -> END
Store (preferences, user_id) feeds intake/clarify; Adzuna feeds fetch;
analytics.py computes every number used by aggregate_and_brief.
```

Key design points:

- **Interrupts, not prompts-in-the-loop.** Clarification and plan approval use LangGraph `interrupt()`; the caller resumes with `Command(resume=...)`. The same graph therefore drives the CLI, the API, and tests identically.
- **Parallel batching.** After fetching, `route_after_fetch` fans out with `Send` — one `analyse_batch` task per chunk of `BATCH_SIZE = 25` postings. Extractions merge into `batch_analyses` with an `operator.add` reducer, so 200+ postings analyse in parallel branches that join at `aggregate_and_brief`.
- **Real tool calling.** `fetch`/`broaden` bind the `@tool search_jobs_adzuna` to the chat model (`chat.bind_tools([search_jobs_adzuna])`), so the model chooses the tool arguments (`what`, `where`, `country_code`, `max_days_old`, `page`, `target_postings`); the graph executes `search_jobs_adzuna.invoke(tool_call["args"])` and collects the returned postings. The tool itself pages through Adzuna when `target_postings > 50`. When no tool-capable LLM is configured (offline/test mode with an injected `search_fn`) or the model returns too few postings to reach `target_postings`, the deterministic `fetch_adzuna_postings` loop tops the set up per title variant.
- **Resilient structured calls.** The default LLM factory wraps structured output in `.with_retry(stop_after_attempt=3)` and, when `FALLBACK_PROVIDER`/`FALLBACK_MODEL` are configured with an API key, `.with_fallbacks([...])` to that provider — before the deterministic builders ever engage.
- **Broaden loop.** If deduplication leaves fewer than `MIN_POSTINGS_THRESHOLD = 10` postings, the graph widens `max_days_old` and fetches again, at most `MAX_BROADEN_ATTEMPTS = 2` times, recording each attempt in `assumptions`.
- **Cross-thread memory vs checkpoints.** The checkpointer (SQLite file locally) stores per-thread state so interrupts can resume. The LangGraph `Store` holds cross-thread preferences keyed `("preferences", user_id)` / `"prefs"` — currently the user's currency, reused on their next run.
- **Every number traceable.** `aggregate_metrics()` computes counts, recency (relative to the newest posting in the set, never the wall clock), employer and skill frequencies, and salary percentiles/min/max in plain Python. The brief LLM receives that metrics dict as `METRICS_JSON` and is instructed to use those figures only; each `Insight` carries the `posting_count` its claim rests on. If the LLM is unavailable, deterministic fallback builders produce the same schemas from the same metrics.

## Confidence thresholds

Confidence is a pure function of a count (`analytics.confidence_for_count`), using the thresholds in `src/talent_scout/config.py`:

| Kind | High | Medium | Low |
| --- | --- | --- | --- |
| Postings (`kind="postings"`, default) | count ≥ 30 | count ≥ 10 | count < 10 |
| Pay disclosures (`kind="pay"`) | count ≥ 15 | count ≥ 5 | count < 5 |

## Running locally

Requires Python 3.11+.

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in your keys
$env:PYTHONPATH = "src"
```

```bash
# POSIX
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys
export PYTHONPATH=src
```

Set `GOOGLE_API_KEY` (default `LLM_PROVIDER=gemini`), `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` for the chosen provider, plus `ADZUNA_APP_ID` / `ADZUNA_APP_KEY`. Optionally set `FALLBACK_PROVIDER` / `FALLBACK_MODEL` (with that provider's key) for structured-call fallback. Keys are read from `.env` only — never hardcode them, never commit `.env`.

Run the tests:

```bash
pytest -v
```

CLI examples (the CLI is interactive when the graph interrupts — answer the clarifying questions, or approve/edit the plan):

```bash
# Clear request: runs straight through and prints the brief
python -m talent_scout.cli run "Data Analyst, Bangalore"

# Ambiguous request: pauses to ask role / seniority / city questions
python -m talent_scout.cli run "Engineer, Texas"

# Ask for approval of the search plan before fetching (edit target_postings if prompted)
python -m talent_scout.cli run "Data Analyst, Bangalore" --confirm-plan

# Write brief.json + brief.md to a folder, and reuse a user identity / thread
python -m talent_scout.cli run "Software Engineer, Austin, Texas" --user-id alice --output-dir out
```

API server:

```bash
$env:PYTHONPATH = "src"   # PowerShell; export PYTHONPATH=src on POSIX
uvicorn talent_scout.api:app --host 0.0.0.0 --port 8000
```

Then open <http://localhost:8000/> for the bundled web UI.

| Method & path | Purpose |
| --- | --- |
| `GET /` | Serves the static web UI (`static/index.html`) |
| `GET /api/health` | Liveness plus configured LLM provider/model and whether Adzuna credentials are present |
| `GET /api/preferences?user_id=...` | Stored currency preference for a user (from the LangGraph Store) |
| `POST /api/runs` | Start a run. Body: `{"request": "...", "confirm_plan": false, "user_id": "default"}`. Returns `status: "interrupted"` with the interrupt payload, or `status: "completed"` with `brief_json`, `brief_markdown`, and `metrics` |
| `POST /api/runs/{thread_id}/resume` | Resume an interrupted run. Body: `{"resume_data": ...}` — a list of answers for clarification, or `{"action": "approve"}` / `{"search_plan": {...}}` for plan approval |

Interactive API docs are available at `/docs` while the server runs.

Docker:

```bash
docker build -t talent-scout .
docker run --rm -p 8000:8000 --env-file .env talent-scout
```

The image (`Dockerfile`, `python:3.12-slim`) installs `requirements.txt`, copies `src/` and `static/`, sets `PYTHONPATH=/app/src`, exposes port 8000, and starts `uvicorn talent_scout.api:app`.

## Sample outputs

`samples/clear_data_analyst_bangalore/` and `samples/ambiguous_engineer_texas/` each contain `brief.json`, `brief.md`, and `qa_transcript.md`. Regenerate them deterministically (offline, no keys needed):

```bash
PYTHONPATH=src python scripts/generate_samples.py --mode fixture
```

Regenerate from live Adzuna data and your configured LLM instead:

```bash
PYTHONPATH=src python scripts/generate_samples.py --mode live
```

Live mode exits with code 2 and a clear error before running anything if the Adzuna or LLM credentials are missing from `.env`.

Honest note on the committed samples: they were generated in **fixture mode**. Postings come from the local fixture (`tests/fixtures/adzuna_sample.json`, 24 invented postings), and the LLM factory deliberately raises so the graph's deterministic fallback builders drive intake, extraction, and the brief. The resulting `brief.json` files are fully schema-validated `MarketBrief` documents produced by the real graph code path — but their wording is template-generated fallback text, not live LLM narration, and the numbers describe the fixture postings, not today's job market.

## Known limitations

- **Static FX rates.** Currency conversion uses the approximate `FX_RATES_TO_USD` table in `config.py`, not live exchange rates. Figures are indicative comparisons, not market-rate conversions.
- **Salary period assumption.** Adzuna postings carry no reliable salary period, so salaries are treated as annual unless a posting explicitly carries a period; hourly/daily/weekly/monthly values are annualised (hourly × 2080) when a period is present.
- **LLM relevance judgement can err.** Batch extraction asks the LLM whether each posting plausibly matches the requested role/location. Close-but-off titles can be marked relevant (and vice versa); the deterministic fallback uses a title-synonym heuristic. Counts downstream inherit those judgements.
- **In-memory Store in the API process.** The API keeps preferences in an in-process `InMemoryStore`, so stored currencies are lost when the API process restarts and are not shared across replicas.
- **SQLite checkpointer is a local file.** Default runs checkpoint to `talent_scout.db` (configurable via `CHECKPOINT_DB`). That is fine for local demos; a deployed service would want a shared, backed-up checkpoint store.
- Salary statistics only describe postings that disclose salary (the brief reports the disclosure rate alongside every pay figure), and all results describe the fetched window (`max_days_old`, default 30 days), not the whole market.
