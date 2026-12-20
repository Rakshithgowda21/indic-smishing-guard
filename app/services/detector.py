from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import joblib

from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    LanguageRouteSummary,
    SanitizationSummary,
    SignalItem,
)
from src.features.sms_features import HandcraftedSmsExtractor
from src.models.explainer import SmishingExplainer
from src.preprocessing.lang_router import LanguageRouter
from src.preprocessing.sanitizer import TextSanitizer
from src.preprocessing.transliterator import OptionalTransliterationAid

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
ID_TO_LABEL = {0: "ham", 1: "spam", 2: "smishing"}

DEBIT_RECEIPT_RE = re.compile(
    r"\b(?:debited|credited|bal(?:ance)?)\b|ಜಮಾ\s*ಆಗಿದೆ|ಖಾತೆಗೆ",
    re.IGNORECASE,
)
BENIGN_COLLAB_RE = re.compile(
    r"\b(?:slides?|deck|docs?|doc|sheet|notes?|agenda|meeting|invite|calendar|repo|pr|commit|draft|minutes|zoom|meet)\b",
    re.IGNORECASE,
)
TEST_OR_DECOY_URL_RE = re.compile(
    r"(?:\.(?:invalid|example|test|localhost|tk|ml|ga|cf|gq|xyz|top|click)\b|hxxp|\[?\.\]?)",
    re.IGNORECASE,
)
KANNADA_PROMO_RE = re.compile(
    r"(?:ರೀಚಾರ್ಜ್|ಆಫರ್|ಡೇಟಾ|ಉಚಿತ|ರಿಯಾಯಿತಿ|ವೋಚರ್|ಸೇಲ್)",
    re.IGNORECASE,
)
PROMO_SPAM_RE = re.compile(
    r"\b(?:coupon|voucher|discount|cashback|flat\s*\d+%?\s*off|\d+%\s*off|sale|deal|recharge|opt\s*out|reply\s*stop|stop\s+ge\s+stop|t&c\s*apply)\b|(?:कूपन|रिवॉर्ड|ऑफर|छूट|रोकने\s*के\s*लिए)",
    re.IGNORECASE,
)


def _normalize_probs(raw: dict[str, float]) -> dict[str, float]:
    clipped = {k: max(0.0, float(v)) for k, v in raw.items()}
    total = sum(clipped.values())
    if total <= 0.0:
        return {"ham": 1.0, "spam": 0.0, "smishing": 0.0}
    norm = {k: round(v / total, 4) for k, v in clipped.items()}
    diff = round(1.0 - sum(norm.values()), 4)
    top_key = max(norm, key=lambda k: norm[k])
    norm[top_key] = round(max(0.0, norm[top_key] + diff), 4)
    return norm


class SmishingDetectorService:
    def __init__(self, artifacts_dir: Path | None = None) -> None:
        env_dir = os.getenv("MODEL_DIR", "artifacts")
        self.artifacts_dir = artifacts_dir or (ROOT / env_dir)

        self.sanitizer = TextSanitizer()
        self.router = LanguageRouter()
        self.gloss_aid = OptionalTransliterationAid()
        self.extractor = HandcraftedSmsExtractor(use_vader=True)
        self.explainer = SmishingExplainer()

        self.fusion = None
        self.model = None
        self.model_loaded = False
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        fusion_path = self.artifacts_dir / "fusion_pipeline.joblib"
        model_path = self.artifacts_dir / "smishing_mlp.joblib"
        if fusion_path.exists() and model_path.exists():
            try:
                self.fusion = joblib.load(fusion_path)
                self.model = joblib.load(model_path)
                self.model_loaded = True
                logger.info("Loaded model artifacts from %s", self.artifacts_dir)
            except Exception as exc:
                logger.exception("Failed to load model artifacts: %s", exc)
                self.fusion = None
                self.model = None
                self.model_loaded = False
        else:
            logger.warning(
                "Artifact files missing in %s (fusion=%s, model=%s)",
                self.artifacts_dir,
                fusion_path.exists(),
                model_path.exists(),
            )

    def analyze(self, req: AnalyzeRequest) -> AnalyzeResponse:
        report = self.sanitizer.sanitize_with_report(req.text)
        route = self.router.route(report.sanitized_text)
        raw_signals = self.explainer.explain_signals(report.sanitized_text, report)
        signals = [SignalItem(**s) for s in raw_signals]

        gloss_preview = (
            self.gloss_aid.gloss_tokens(report.sanitized_text) if req.include_gloss else None
        )

        san_summary = SanitizationSummary(
            zero_width_removed=report.zero_width_removed,
            homoglyphs_folded=report.homoglyphs_folded,
            urls_deobfuscated=report.urls_deobfuscated,
            bangla_detected=report.bangla_detected,
        )
        lang_summary = LanguageRouteSummary(
            primary_script=route.primary_script,
            codemix_dialect=route.codemix_dialect,
            script_counts=route.script_counts,
        )

        if report.bangla_detected or route.bangla_blocked:
            return AnalyzeResponse(
                label="blocked_bangla",
                risk_score=0.0,
                probabilities={"ham": 0.0, "spam": 0.0, "smishing": 0.0},
                sanitized_text=report.sanitized_text,
                gloss_preview=gloss_preview,
                sanitization=san_summary,
                language_route=lang_summary,
                signals=signals,
                model_loaded=self.model_loaded,
            )

        sig = self.extractor.extract_signals_summary(
            report.sanitized_text, sender_header=req.sender_header
        )
        url_count = sig["url_count"]
        suspicious_domain_hits = sig["suspicious_domain_hits"]
        phone_count = sig["phone_count"]
        otp_hits = sig["otp_hits"]
        kyc_hits = sig["kyc_hits"]
        courier_hits = sig["courier_hits"]
        upi_hits = sig["upi_hits"]
        urgency_hits = sig["urgency_hits"]
        money_hits = sig["money_hits"]
        promo_hits = sig["promo_hits"]
        co_occ = sig["co_occurrence_score"]
        sender_risk = sig["sender_risk_score"]

        if self.model_loaded and self.fusion is not None and self.model is not None:
            X_vec = self.fusion.transform(
                [report.sanitized_text], sender_headers=[req.sender_header]
            )
            probs_arr = self.model.predict_proba(X_vec)[0]
            classes = list(getattr(self.model, "classes_", [0, 1, 2]))
            mlp_probs = {"ham": 0.0, "spam": 0.0, "smishing": 0.0}
            for cls_id, p in zip(classes, probs_arr):
                lbl = ID_TO_LABEL.get(int(cls_id), "ham")
                mlp_probs[lbl] = float(p)
        else:
            mlp_probs = {"ham": 0.5, "spam": 0.3, "smishing": 0.2}

        evasion_hits = float(
            report.zero_width_removed + report.homoglyphs_folded + report.urls_deobfuscated
        )
        has_link_or_callback = (url_count > 0) or (suspicious_domain_hits > 0) or (phone_count > 0)
        has_coercion_or_cred = (otp_hits > 0) or (kyc_hits > 0) or (courier_hits > 0)
        has_decoy_or_defang = bool(TEST_OR_DECOY_URL_RE.search(req.text or ""))
        has_promo_cue = (
            promo_hits > 0
            or bool(KANNADA_PROMO_RE.search(report.sanitized_text))
            or bool(PROMO_SPAM_RE.search(report.sanitized_text))
        )

        threat_score = 0.0
        if otp_hits > 0 and (upi_hits > 0 or kyc_hits > 0 or url_count > 0 or evasion_hits > 0):
            threat_score = max(threat_score, 0.90)
        if courier_hits > 0 and (has_link_or_callback or money_hits > 0 or urgency_hits > 0):
            threat_score = max(threat_score, 0.88)
        if kyc_hits > 0 and (has_link_or_callback or urgency_hits > 0 or upi_hits > 0):
            threat_score = max(threat_score, 0.88)
        if evasion_hits > 0 and (has_coercion_or_cred or upi_hits > 0):
            threat_score = max(threat_score, 0.87)
        if suspicious_domain_hits > 0 and (
            has_coercion_or_cred or upi_hits > 0 or urgency_hits > 0
        ):
            threat_score = max(threat_score, 0.87)
        if co_occ >= 4.0 and has_coercion_or_cred:
            threat_score = max(threat_score, 0.84)

        is_debit_receipt = (
            bool(DEBIT_RECEIPT_RE.search(report.sanitized_text))
            and not has_link_or_callback
            and not has_coercion_or_cred
            and evasion_hits == 0
        )

        benign_otp_only = (
            otp_hits > 0
            and not has_link_or_callback
            and kyc_hits == 0
            and courier_hits == 0
            and evasion_hits == 0
        )

        is_promo_spam = (
            has_promo_cue
            and kyc_hits == 0
            and courier_hits == 0
            and otp_hits == 0
            and upi_hits == 0
        )

        is_benign_link_ham = (
            url_count > 0
            and not has_coercion_or_cred
            and upi_hits == 0
            and money_hits == 0
            and not has_promo_cue
            and urgency_hits == 0
            and evasion_hits == 0
            and sender_risk < 0.9
            and (
                bool(BENIGN_COLLAB_RE.search(report.sanitized_text))
                or (
                    not has_decoy_or_defang
                    and mlp_probs["ham"] >= max(mlp_probs["smishing"], mlp_probs["spam"])
                )
            )
        )

        is_benign_note = (
            not has_link_or_callback
            and not has_coercion_or_cred
            and upi_hits == 0
            and money_hits == 0
            and not has_promo_cue
            and evasion_hits == 0
            and sender_risk < 0.9
        )

        blended = {
            "ham": mlp_probs["ham"],
            "spam": mlp_probs["spam"],
            "smishing": mlp_probs["smishing"],
        }

        if is_promo_spam and not has_coercion_or_cred and upi_hits == 0:
            effective_promo = max(promo_hits, 1)
            spam_p = max(mlp_probs["spam"], 0.84 + min(0.12, 0.04 * effective_promo))
            smish_p = min(mlp_probs["smishing"], 0.06)
            ham_p = max(0.02, 1.0 - spam_p - smish_p)
            blended = {"spam": spam_p, "smishing": smish_p, "ham": ham_p}
        elif threat_score >= 0.84:
            smish_p = max(mlp_probs["smishing"], threat_score)
            rem = max(0.02, 1.0 - smish_p)
            spam_ratio = 0.72 if (url_count > 0 or has_promo_cue) else 0.30
            blended = {
                "smishing": smish_p,
                "spam": rem * spam_ratio,
                "ham": rem * (1.0 - spam_ratio),
            }
        elif is_debit_receipt or benign_otp_only:
            ham_p = max(mlp_probs["ham"], 0.84)
            smish_p = min(mlp_probs["smishing"], 0.05)
            spam_p = max(0.02, 1.0 - ham_p - smish_p)
            blended = {"ham": ham_p, "spam": spam_p, "smishing": smish_p}
        elif is_benign_link_ham:
            ham_p = max(mlp_probs["ham"], 0.78)
            smish_p = min(mlp_probs["smishing"], 0.10)
            spam_p = max(0.02, 1.0 - ham_p - smish_p)
            blended = {"ham": ham_p, "spam": spam_p, "smishing": smish_p}
        elif is_benign_note:
            ham_p = max(mlp_probs["ham"], 0.82)
            smish_p = min(mlp_probs["smishing"], 0.06)
            spam_p = min(mlp_probs["spam"], 0.12)
            blended = {"ham": ham_p, "spam": spam_p, "smishing": smish_p}
        elif sender_risk >= 0.9 and url_count > 0 and not has_promo_cue:
            blended["smishing"] = max(blended["smishing"], 0.68)
            blended["ham"] = min(blended["ham"], 0.14)

        prob_map = _normalize_probs(blended)
        label = max(prob_map, key=lambda k: prob_map[k])

        risk_score = round(
            min(
                1.0,
                max(
                    0.0,
                    prob_map["smishing"]
                    + 0.25 * prob_map["spam"]
                    + (0.08 if (suspicious_domain_hits > 0 and not is_benign_link_ham) else 0.0),
                ),
            ),
            4,
        )

        return AnalyzeResponse(
            label=label,  # type: ignore[arg-type]
            risk_score=risk_score,
            probabilities=prob_map,
            sanitized_text=report.sanitized_text,
            gloss_preview=gloss_preview,
            sanitization=san_summary,
            language_route=lang_summary,
            signals=signals,
            model_loaded=self.model_loaded,
        )

    def get_metrics(self) -> dict[str, Any]:
        def _read_json(path: Path, default: Any) -> Any:
            if path.exists():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    return default
            return default

        return {
            "train_metrics": _read_json(self.artifacts_dir / "train_metrics.json", {}),
            "lodo_results": _read_json(self.artifacts_dir / "lodo_results.json", []),
            "robustness_results": _read_json(
                self.artifacts_dir / "robustness_results.json", {}
            ),
        }