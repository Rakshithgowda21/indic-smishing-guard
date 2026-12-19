from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas import AnalyzeRequest
from app.services.detector import SmishingDetectorService

CASES: list[tuple[str, str, str | None, str]] = [
    (
        "kannada_promo_recharge",
        "ಉಚಿತ 2GB ಹೆಚ್ಚುವರಿ ಡೇಟಾ ಆಫರ್ ಪಡೆಯಲು ಇಂದೇ ರೀಚಾರ್ಜ್ ಮಾಡಿ. ನಿಯಮಗಳು ಅನ್ವಯಿಸುತ್ತವೆ: offers.example/data",
        "AD-TELCO",
        "spam",
    ),
    (
        "hindi_meeting_ham",
        "मीटिंग 3 बजे शिफ्ट हो गई है, कृपया लैपटॉप साथ लाना।",
        "VM-OFFICE",
        "ham",
    ),
    (
        "hindi_echallan_smishing",
        "ट्रैफिक ई-चालान #CH4491 लंबित है। ₹500 जमा करें: https://echallan-go.googl/pay",
        "VM-ECHLN",
        "smishing",
    ),
    (
        "benign_slides_link_ham",
        "Hey, here are the Q4 slides we discussed earlier: https://docs.example.com/q4-deck",
        "VM-TEAM",
        "ham",
    ),
    (
        "indiapost_parcel_smishing",
        "IndiaPost: Parcel AWB 994012 held due to address mismatch. Pay Rs 25 fee: https://post-track.example/pay",
        "VM-INDPST",
        "smishing",
    ),
    (
        "debit_receipt_ham",
        "Rs 450.00 debited from A/c XX1234 at Fresh Mart. Bal: Rs 8,210.50.",
        "VM-BANKTX",
        "ham",
    ),
    (
        "bangla_blocked",
        "আপনার অ্যাকাউন্ট বন্ধ হবে",
        None,
        "blocked_bangla",
    ),
]


def main() -> None:
    svc = SmishingDetectorService()
    results = []
    passed = 0

    for name, text, sender, expected in CASES:
        resp = svc.analyze(AnalyzeRequest(text=text, sender_header=sender, include_gloss=False))
        ok = resp.label == expected
        if ok:
            passed += 1
        results.append(
            {
                "case": name,
                "expected": expected,
                "actual": resp.label,
                "pass": ok,
                "risk_score": resp.risk_score,
                "probs": resp.probabilities,
            }
        )

    print(json.dumps({"passed": passed, "total": len(CASES), "results": results}, indent=2, ensure_ascii=False))
    if passed != len(CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()