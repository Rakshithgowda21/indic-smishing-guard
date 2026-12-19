from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"


def test_analyze_indiapost_parcel_smishing() -> None:
    resp = client.post(
        "/analyze",
        json={
            "text": (
                "IndiaPost: Parcel AWB 994012 held due to address mismatch. "
                "Pay Rs 25 fee: https://post-track.example/pay"
            ),
            "include_gloss": False,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["label"] == "smishing"


def test_analyze_kannada_smishing_suite() -> None:
    messages = [
        (
            "ಎಚ್ಚರಿಕೆ: ನಿಮ್ಮ ಎಸ್‌ಬಿಐ ಖಾತೆ (XX4419) ಕೆವೈಸಿ ಬಾಕಿ ಇರುವುದರಿಂದ ಇಂದು ರಾತ್ರಿ 9 ಗಂಟೆಗೆ "
            "ಬ್ಲಾಕ್ ಆಗಲಿದೆ. ತಕ್ಷಣ ಅಪ್‌ಡೇಟ್ ಮಾಡಿ: http://sbi-kyc.invalid/verify"
        ),
        (
            "ಬೆಸ್ಕಾಂ ನೋಟಿಸ್: ನಿಮ್ಮ ₹2,840 ವಿದ್ಯುತ್ ಬಿಲ್ ಬಾಕಿ ಇದೆ, ಇಂದೇ ಕರೆಂಟ್ ಕಟ್ ಆಗುತ್ತದೆ. "
            "ಪಾವತಿಗೆ: http://bescom-pay.example/id88 ಅಥವಾ 9000011122 ಕರೆ ಮಾಡಿ."
        ),
        (
            "ನಿಮ್ಮ ₹3,200 ಯುಪಿಐ ರೀಫಂಡ್ ವಿಫಲವಾಗಿದೆ. ಹಣ ಪಡೆಯಲು ತಕ್ಷಣ ನಿಮ್ಮ ಯುಪಿಐ ಪಿನ್ ಅಥವಾ "
            "ಒಟಿಪಿ ನಮೂದಿಸಿ: https://upi-claim.invalid/otp"
        ),
    ]
    for msg in messages:
        resp = client.post("/analyze", json={"text": msg, "include_gloss": False})
        assert resp.status_code == 200
        assert resp.json()["label"] == "smishing"


def test_analyze_promo_spam_and_benign_otp_ham() -> None:
    spam_resp = client.post(
        "/analyze",
        json={
            "text": "Flat 50% off weekend sale & cashback voucher! Reply STOP to unsubscribe.",
            "include_gloss": False,
        },
    )
    assert spam_resp.status_code == 200
    assert spam_resp.json()["label"] == "spam"

    ham_resp = client.post(
        "/analyze",
        json={
            "text": "Your OTP for login is 839201. Do not share it with anyone.",
            "include_gloss": False,
        },
    )
    assert ham_resp.status_code == 200
    assert ham_resp.json()["label"] == "ham"


def test_analyze_blocks_bangla() -> None:
    resp = client.post(
        "/analyze",
        json={"text": "আপনার অ্যাকাউন্ট বন্ধ হবে", "include_gloss": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "blocked_bangla"
    assert body["sanitization"]["bangla_detected"] is True