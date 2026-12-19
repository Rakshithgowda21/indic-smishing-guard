from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="SMS or message text to analyze")
    sender_header: str | None = Field(default=None, max_length=32, description="Optional DLT/sender ID")
    include_gloss: bool = Field(default=True, description="Include lightweight code-mix UI gloss aid")


class SignalItem(BaseModel):
    token: str
    category: str
    weight: float
    reason: str


class SanitizationSummary(BaseModel):
    zero_width_removed: int
    homoglyphs_folded: int
    urls_deobfuscated: int
    bangla_detected: bool


class LanguageRouteSummary(BaseModel):
    primary_script: str
    codemix_dialect: str | None
    script_counts: dict[str, int]


class AnalyzeResponse(BaseModel):
    label: Literal["ham", "spam", "smishing", "blocked_bangla"]
    risk_score: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    sanitized_text: str
    gloss_preview: str | None = None
    sanitization: SanitizationSummary
    language_route: LanguageRouteSummary
    signals: list[SignalItem]
    model_loaded: bool


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    artifacts_dir: str


class MetricsResponse(BaseModel):
    train_metrics: dict
    lodo_results: list[dict]
    robustness_results: dict