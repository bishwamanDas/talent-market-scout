"""FastAPI surface for Talent Market Scout (local demo)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel

from .config import DEFAULT_MODELS, get_settings
from .graph import build_graph
from .rendering import brief_json as rendering_brief_json
from .rendering import render_markdown


class RunRequest(BaseModel):
    request: str
    confirm_plan: bool = False
    user_id: str = "default"


class ResumeRequest(BaseModel):
    resume_data: Any = None


def _initial_state(request: str, user_id: str, confirm_plan: bool) -> dict[str, Any]:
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


def _interrupt_payload(result: Any) -> Any:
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


def _result_payload(thread_id: str, result: Any, graph: Any = None, config: Any = None) -> dict[str, Any]:
    # graph/config are part of the helper contract (reserved for callers/tests).
    del graph, config
    result = result or {}
    interrupt = _interrupt_payload(result)
    if interrupt is not None:
        return {
            "thread_id": thread_id,
            "status": "interrupted",
            "interrupt": interrupt,
            "brief_json": None,
            "brief_markdown": None,
            "metrics": None,
        }

    brief = result.get("market_brief") if isinstance(result, dict) else None
    metrics = result.get("aggregated_metrics") if isinstance(result, dict) else None

    if brief is None:
        brief_payload = None
    elif hasattr(brief, "model_dump"):
        brief_payload = brief.model_dump()
    elif isinstance(brief, dict):
        brief_payload = brief
    else:
        try:
            brief_payload = rendering_brief_json(brief)
        except Exception:
            brief_payload = brief

    brief_markdown = render_markdown(brief, metrics) if brief else None
    return {
        "thread_id": thread_id,
        "status": "completed",
        "interrupt": None,
        "brief_json": brief_payload,
        "brief_markdown": brief_markdown,
        "metrics": metrics,
    }


def create_app(graph: Any = None, store: Any = None) -> FastAPI:
    if store is None:
        store = InMemoryStore()
    if graph is None:
        graph = build_graph(store=store)

    app = FastAPI(title="Talent Market Scout")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # local demo only
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/")
    def root() -> Any:
        index_path = Path(__file__).resolve().parents[2] / "static" / "index.html"
        if not index_path.is_file():
            return JSONResponse(status_code=404, content={"detail": "static/index.html not found"})
        return FileResponse(index_path)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        settings = get_settings()
        provider = getattr(settings, "llm_provider", None)
        model = getattr(settings, "llm_model", None) or DEFAULT_MODELS.get(provider)
        return {
            "status": "ok",
            "llm_provider": provider,
            "llm_model": model,
            "adzuna_configured": bool(
                getattr(settings, "adzuna_app_id", None) and getattr(settings, "adzuna_app_key", None)
            ),
        }

    @app.get("/api/preferences")
    def preferences(user_id: str = "default") -> dict[str, Any]:
        item = None
        try:
            item = store.get(("preferences", user_id), "prefs")
        except Exception:
            item = None
        value: Any = None
        if item is not None:
            value = getattr(item, "value", None)
            if value is None and isinstance(item, dict):
                value = item.get("value")
        currency = value.get("currency") if isinstance(value, dict) else None
        return {"user_id": user_id, "currency": currency}

    @app.post("/api/runs")
    def create_run(body: RunRequest) -> dict[str, Any]:
        thread_id = uuid.uuid4().hex
        config = {"configurable": {"thread_id": thread_id}}
        initial = _initial_state(body.request, body.user_id, body.confirm_plan)
        try:
            result = graph.invoke(initial, config)
            return _result_payload(thread_id, result, graph, config)
        except HTTPException:
            raise
        except Exception as exc:  # documented: surface invoke failures as 500
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/runs/{thread_id}/resume")
    def resume_run(thread_id: str, body: ResumeRequest) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        try:
            result = graph.invoke(Command(resume=body.resume_data), config)
            return _result_payload(thread_id, result, graph, config)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


app = create_app()
