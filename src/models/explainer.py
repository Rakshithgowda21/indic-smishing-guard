from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.features.sms_features import (
    KYC_RE,
    MONEY_RE,
    OTP_RE,
    PHONE_RE,
    UPI_RE,
    URGENCY_RE,
    URL_RE,
)
from src.preprocessing.sanitizer import SanitizationReport


@dataclass
class TokenSignal:
    token: str
    category: str
    weight: float


class SmishingExplainer:
    """Produces human-readable security signals and optional LIME-style attributions."""

    def explain_signals(self, sanitized_text: str, report: SanitizationReport) -> list[dict[str, Any]]:
        signals: list[dict[str, Any]] = []

        if report.zero_width_removed > 0:
            signals.append(
                {
                    "token": "ZERO_WIDTH_CHARS",
                    "category": "evasion",
                    "weight": min(1.0, 0.25 * report.zero_width_removed),
                    "reason": f"Removed {report.zero_width_removed} invisible/zero-width character(s)",
                }
            )
        if report.homoglyphs_folded > 0:
            signals.append(
                {
                    "token": "HOMOGLYPHS",
                    "category": "evasion",
                    "weight": min(1.0, 0.2 * report.homoglyphs_folded),
                    "reason": f"Folded {report.homoglyphs_folded} confusable/homoglyph character(s)",
                }
            )
        if report.urls_deobfuscated > 0:
            signals.append(
                {
                    "token": "OBFUSCATED_URL",
                    "category": "url",
                    "weight": 0.85,
                    "reason": "De-obfuscated masked URL/scheme (e.g., hxxp or [.])",
                }
            )

        rules = [
            (URL_RE, "url", 0.8, "Suspicious link or domain detected"),
            (OTP_RE, "credential", 0.85, "OTP/PIN/CVV reference detected"),
            (KYC_RE, "kyc_threat", 0.85, "KYC/account-suspension pressure detected"),
            (UPI_RE, "payment", 0.75, "UPI/payment handle or mandate term detected"),
            (URGENCY_RE, "urgency", 0.65, "Time-pressure / urgency cue detected"),
            (MONEY_RE, "financial", 0.55, "Monetary amount or prize reference detected"),
            (PHONE_RE, "phone", 0.45, "Phone number detected"),
        ]

        seen: set[tuple[str, str]] = set()
        for pattern, category, weight, reason in rules:
            for match in pattern.finditer(sanitized_text):
                tok = match.group(0).strip()
                key = (tok.lower(), category)
                if tok and key not in seen:
                    seen.add(key)
                    signals.append(
                        {
                            "token": tok,
                            "category": category,
                            "weight": weight,
                            "reason": reason,
                        }
                    )

        return signals[:12]

    def lime_top_features(
        self,
        model: Any,
        feature_vector: np.ndarray,
        class_idx: int,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Fast perturbation-based local attribution compatible with any predict_proba model."""
        if feature_vector.ndim == 2:
            x = feature_vector[0].copy()
        else:
            x = feature_vector.copy()

        base_probs = model.predict_proba(x.reshape(1, -1))[0]
        base_score = float(base_probs[class_idx])

        impacts: list[tuple[int, float]] = []
        for i in range(len(x)):
            perturbed = x.copy()
            perturbed[i] = 0.0
            p_new = float(model.predict_proba(perturbed.reshape(1, -1))[0][class_idx])
            impacts.append((i, abs(base_score - p_new)))

        impacts.sort(key=lambda pair: pair[1], reverse=True)
        return [
            {"feature_index": idx, "attribution": round(val, 4)}
            for idx, val in impacts[:top_k]
            if val > 0.0
        ]