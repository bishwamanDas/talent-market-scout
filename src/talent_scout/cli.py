"""CLI for Talent Market Scout."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from .graph import build_graph
from .rendering import render_markdown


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


def _prompt_int(label: str, current: Any) -> Any:
    raw = input(f"{label} [{current}]: ").strip()
    if not raw:
        return current
    try:
        return int(raw)
    except ValueError:
        return current


def _handle_interrupt(payload: Any) -> Any:
    if isinstance(payload, list):
        payload = {"type": "clarification", "questions": payload}
    if not isinstance(payload, dict):
        return input("Response: ")

    payload_type = payload.get("type")

    if payload_type == "clarification":
        reasons = payload.get("reasons") or payload.get("ambiguity_reasons") or []
        questions = (
            payload.get("questions")
            or payload.get("clarifying_questions")
            or payload.get("clarification_questions")
            or []
        )
        for reason in reasons:
            print(f"- {reason}")
        for index, question in enumerate(questions, start=1):
            print(f"{index}. {question}")
        return [input(f"Answer {index}: ").strip() for index in range(1, len(questions) + 1)]

    if payload_type == "plan_approval":
        plan = payload.get("search_plan") or payload.get("plan") or payload
        print(json.dumps(plan, indent=2, default=str))
        choice = input(
            "Approve plan? [Y]es / [E]dit target_postings & max_days_old / [Enter]=approve: "
        )
        if choice.strip().lower().startswith("e"):
            updated = dict(plan) if isinstance(plan, dict) else {}
            updated["target_postings"] = _prompt_int(
                "target_postings", updated.get("target_postings")
            )
            updated["max_days_old"] = _prompt_int(
                "max_days_old", updated.get("max_days_old")
            )
            return {"search_plan": updated}
        return {"action": "approve"}

    return input("Response: ")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="talent-scout")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("request", type=str)
    run_parser.add_argument("--confirm-plan", action="store_true")
    run_parser.add_argument("--user-id", default="default")
    run_parser.add_argument("--thread-id", default=None)
    run_parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    if args.command != "run":
        parser.error("run is required")
        return

    thread_id = args.thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
    graph = build_graph()
    initial = _initial_state(args.request, args.user_id, args.confirm_plan)
    result = graph.invoke(initial, config)

    while _interrupt_payload(result) is not None:
        resume = _handle_interrupt(_interrupt_payload(result))
        result = graph.invoke(Command(resume=resume), config)

    result = result or {}
    brief = result.get("market_brief")
    metrics = result.get("aggregated_metrics")
    if brief is None:
        return

    markdown = render_markdown(brief, metrics)
    print(markdown)

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        brief_payload = brief.model_dump() if hasattr(brief, "model_dump") else brief
        (output_dir / "brief.json").write_text(
            json.dumps(brief_payload, indent=2, default=str), encoding="utf-8"
        )
        (output_dir / "brief.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
