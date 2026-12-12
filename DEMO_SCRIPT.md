# Demo Script — Talent Market Scout (2–3 minutes)

Setup before you start: venv active, `PYTHONPATH=src`, `.env` filled in (or use the fixture samples if offline). Have `samples/clear_data_analyst_bangalore/brief.md`, `WRITEUP.md`, and this file open.

## Timed walkthrough

| Time | Say / do |
| --- | --- |
| 0:00–0:25 | **Hook.** "Hiring teams ask vague questions — 'Engineer, Texas' — and generic chatbots guess. This agent clarifies, shows its search plan, fetches live postings, and returns a brief where every number is computed in Python, not invented by the LLM." Run: `python -m talent_scout.cli run "Data Analyst, Bangalore"` — let it complete and print the brief. |
| 0:25–0:55 | **Architecture.** Point at the README mermaid diagram. "Intake parses the request; fetch searches Adzuna per title variant; `Send` fans out batches of 25 postings to parallel analysis; a reducer merges them; deterministic analytics computes the metrics; only then does the LLM narrate." |
| 0:55–1:40 | **Interrupt demo.** Run `python -m talent_scout.cli run "Engineer, Texas"`. It pauses with 3 questions (role, seniority, city). Answer `Software engineer` / `Mid-level` / `Austin, Texas`. "That's a LangGraph `interrupt()` resumed with `Command(resume=...)` — the CLI, API, and tests all resume the same way." Optionally show `--confirm-plan` pausing before any API spend. |
| 1:40–2:10 | **Traceability.** Open the printed brief / `brief.md`. "Demand says 12 postings, confidence Medium — because 10 is the medium threshold, from `config.py`. Salary band is the median of disclosed salaries only, converted with the static FX table, and the disclosure rate is printed next to it." Open `brief.json` and point at `run_notes`. |
| 2:10–2:40 | **Failure handling.** "If Adzuna 429s, the tool retries and returns warnings instead of crashing. If fewer than 10 postings come back, the graph broadens the date window twice. With zero postings it still returns a brief whose demand count is 0." Mention the fixture samples honestly: *"The committed samples are deterministic-fallback runs over a local fixture — schema-valid, but not live LLM output."* |
| 2:40–3:00 | **Close.** "Tests cover the analytics, the Adzuna pagination/retry logic with a mock transport, and eight graph scenarios including interrupts, broadening, 210-posting batches, and Store memory. Happy to take questions." |

If live calls are unavailable, substitute: `PYTHONPATH=src python scripts/generate_samples.py --mode fixture`, then open the generated `samples/*/brief.md` files and narrate the same beats.

## Cheat sheet — every `ScoutState` field

| Field | One-line meaning |
| --- | --- |
| `raw_request` | The user's original free-text request, exactly as typed. |
| `user_id` | Identity used to load/save cross-thread Store preferences. |
| `confirm_plan` | Caller flag: pause for plan approval before fetching when true. |
| `intake` | Structured `IntakeData` (role, location, country, seniority, work mode, target currency). |
| `is_ambiguous` | True when intake could not plan a reliable search without clarification. |
| `ambiguity_reasons` | Human-readable reasons for ambiguity (shown in the clarification interrupt). |
| `clarifying_questions` | Up to 3 questions asked when the request is ambiguous. |
| `clarification_qa` | Recorded question/answer pairs from the clarification round (goes into `RunNotes`). |
| `clarification_rounds` | How many clarification rounds have run; capped at 1 so vague answers can't loop. |
| `search_plan` | `SearchPlan`: title variants, location, country code, `max_days_old`, `target_postings`. |
| `broaden_attempts` | How many times the fetch was broadened for thin results (max 2). |
| `raw_postings` | All posting dicts fetched so far, before deduplication. |
| `deduped_postings` | Postings after `dedupe_postings` normalisation (what gets analysed). |
| `batch_postings` | The single chunk handed to one `analyse_batch` Send task. |
| `batch_analyses` | Per-posting `BatchExtraction`s, merged across parallel batches by `operator.add`. |
| `aggregated_metrics` | Deterministic metrics dict (counts, recency, compensation, top skills/employers). |
| `market_brief` | Final `MarketBrief`: summary, insights, recommendations, outlook, run notes. |
| `api_warnings` | Non-fatal search/API warnings accumulated across fetch attempts. |
| `assumptions` | Inferences and fallbacks recorded as the run proceeded (rendered in run notes). |

## The 3 conditional edges

| Edge | Function | Decision |
| --- | --- | --- |
| After intake | `route_after_intake` | Ambiguous and not yet clarified → `clarify`; otherwise → `plan_search`. |
| After planning | `route_after_plan` | `confirm_plan` set → `confirm_plan` interrupt node; otherwise → `fetch`. |
| After fetch (and after broaden) | `route_after_fetch` | Deduped postings < 10 (`MIN_POSTINGS_THRESHOLD`) and attempts < 2 (`MAX_BROADEN_ATTEMPTS`) → `broaden`; else if any postings → `Send` batch fan-out to `analyse_batch`; else (zero) → straight to `aggregate_and_brief`. |

## Concepts in one breath each

- **Interrupt / `Command(resume)`:** `interrupt(payload)` suspends the thread in the checkpointer and returns the payload to the caller; the caller later sends `Command(resume=value)` on the same `thread_id` and the node continues with that value. No bespoke session code in CLI or API.
- **Send batching:** `route_after_fetch` returns one `Send("analyse_batch", {"batch_postings": chunk, ...})` per chunk of `BATCH_SIZE = 25`. LangGraph runs those branches in parallel; `batch_analyses` uses an `operator.add` reducer so results append instead of overwriting. Among other things this is why the >200-posting test passes without special code.
- **Store:** the checkpointer remembers *this thread*; the Store remembers *this user across threads*. Intake reads `("preferences", user_id)` / `"prefs"`, and writes the currency back after parsing — the store-memory test runs one EUR thread, then a fresh Bangalore thread, and the second brief still reports in EUR.
- **Deterministic analytics:** `analytics.py` has no LLM and no wall clock — recency is measured against the newest posting in the set, percentiles are linear interpolation, FX uses the static `FX_RATES_TO_USD` table, canonical skills merge `Postgres`/`PostgreSQL` spellings, and confidence is a threshold lookup. Same postings in, same numbers out; the LLM only narrates `METRICS_JSON` into insight text, with each insight pinned to a `posting_count`.

## Likely interview Q&A

**Why LangGraph interrupts instead of asking questions in the CLI loop?**
Because the pause/resume logic then lives in the graph, not in each frontend. The CLI prompts, the API returns `status: "interrupted"` plus the payload, and tests resume with `Command` — one code path, and the paused run is checkpointed so it survives a restart.

**Why not let the LLM compute the salary statistics?**
LLMs are unreliable at counting and percentile arithmetic over hundreds of postings, and their figures can't be audited. Python computes the metrics once; the model phrases them and each insight carries the exact count it rests on. If the model is down, deterministic fallbacks still produce a valid brief.

**How does it handle 200+ postings without blowing up context or time?**
Fetch deduplicates first, then `Send` splits postings into batches of 25 that analyse in parallel branches and merge via an `operator.add` reducer. Each batch prompt contains only its chunk. The graph test feeds 210 postings and asserts all 210 extractions and the relevant count.

**What happens when Adzuna rate-limits or times out?**
The client retries 429/5xx/timeout with backoff and never raises; failures become warnings. Those warnings land in `api_warnings`, then in the brief's run notes. If results are thin it broadens the window twice; if empty it still returns a brief reporting zero demand.

**What's the difference between the checkpointer and the Store?**
Checkpointer = per-thread execution state (that's what makes interrupts resumable). Store = cross-thread key-value memory keyed by user — currently the preferred currency. Confusing the two is how you end up re-asking users things they already told you.

**How do you stop the brief hallucinating numbers?**
Three layers: the brief prompt restricts the model to `METRICS_JSON` figures; confidence labels come from a fixed threshold function, not the model's judgement; and every `Insight` requires a `posting_count` that exists in the metrics. The fallback brief builder doesn't use an LLM at all.

**What are the honest limitations?**
Static FX rates, Adzuna's missing salary-period field (annual assumed), LLM relevance calls that can misjudge borderline titles, an in-memory Store in the API process, and a local SQLite checkpointer. All are listed in the README's "Known limitations" rather than hidden.
