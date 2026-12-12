"""Pydantic schemas shared across intake, extraction, and the brief."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class IntakeData(BaseModel):
    role: str
    location: str
    country_code: str = ""
    seniority: str | None = None
    work_mode: str | None = None
    target_currency: str | None = None


class IntakeAssessment(BaseModel):
    intake: IntakeData
    is_ambiguous: bool
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)


class IntakeUpdate(BaseModel):
    role: str | None = None
    location: str | None = None
    country_code: str | None = None
    seniority: str | None = None
    work_mode: str | None = None
    target_currency: str | None = None
    assumptions: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1)
    location: str
    country_code: str
    max_days_old: int = 30
    target_postings: int = 50


class BatchExtraction(BaseModel):
    posting_id: str
    is_relevant: bool = True
    canonical_skills: list[str] = Field(default_factory=list)
    normalized_title: str = ""


class BatchResult(BaseModel):
    postings: list[BatchExtraction]


class Insight(BaseModel):
    title: str
    detail: str
    confidence: Confidence
    posting_count: int


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: str
    top_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    label: HiringOutlookLabel
    reason: str


class RunNotes(BaseModel):
    clarification_qa: list[dict[str, str]] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    broaden_attempts: int = 0
    confidence_thresholds_used: str = ""
    assumptions_and_limitations: list[str] = Field(default_factory=list)


class BriefCore(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook


class MarketBrief(BriefCore):
    run_notes: RunNotes
