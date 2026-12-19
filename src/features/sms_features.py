from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9.-]+\.(?:in|com|org|net|xyz|top|co|bank|invalid|example|ly|gl|me|cc|tk|ml|ga|cf|gq|googl)\b)",
    re.IGNORECASE,
)
SUSPICIOUS_DOMAIN_RE = re.compile(
    r"\b(?:bit\.ly|tinyurl\.com|t\.co|cutt\.ly|is\.gd|rb\.gy|ow\.ly|goo\.gl|[\w-]+\.(?:invalid|example|test|localhost|xyz|top|click|gq|tk|ml|cf|ga|googl))\b",
    re.IGNORECASE,
)
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?\d{10}\b")

# Credential / auth theft (Bangla excluded)
OTP_RE = re.compile(
    r"(?:"
    r"\b(?:otp|one[\s-]?time[\s-]?password|pin|cvv|mpin|passcode|password|netbanking|login\s*id)\b"
    r"|ಒಟಿಪಿ|ಪಿನ್|ಪಾಸ್‌ವರ್ಡ್|ಪಾಸ್ವರ್ಡ್"
    r"|ओटीपी|पिन|पासवर्ड"
    r"|ஓடிபி|பின்"
    r"|ఓటీపీ|పిన్"
    r"|ഒടിപി|പിൻ"
    r"|ઓટીપી|પિન"
    r"|ਓਟੀਪੀ|ਪਿੰਨ"
    r")",
    re.IGNORECASE,
)

# Account suspension / KYC / utility cut / tax / e-challan / refund coercion
KYC_RE = re.compile(
    r"(?:"
    r"\b(?:kyc|pan|aadhaar|aadhar|verify|suspend|suspended|blocked|block|expire|expired|freeze|frozen|mandate|khata|bijli|bescom|notice|bill|refund|failed|deactivat\w*|reactivat\w*|sim\s*swap|income\s*tax|e-?challan|challan|fine|penalty|warrant|pending)\b"
    r"|ಕೆವೈಸಿ|ಖಾತೆ|ಬ್ಲಾಕ್|ಅಪ್‌ಡೇಟ್|ಅಪ್ಡೇಟ್|ಸ್ಥಗಿತ|ನಿರ್ಬಂಧ|ಪ್ಯಾನ್|ಆಧಾರ್|ಬೆಸ್ಕಾಂ|ನೋಟಿಸ್|ವಿದ್ಯುತ್|ಬಿಲ್|ಕರೆಂಟ್|ಕಟ್|ಬಾಕಿ|ರೀಫಂಡ್|ವಿಫಲ|ಚಲನ್|ದಂಡ"
    r"|केवाईसी|खाता|ब्लॉक|अपडेट|बंद|पैन|आधार|बिजली|बिल|रिफंड|रद्द|ई-चालान|ईचालान|चालान|ट्रैफिक|लंबित|जुर्माना|जमा\s*करें|भुगतान\s*करें"
    r"|கேஒய்சி|கணக்கு|முடக்கம்|அப்டேட்|நிறுத்த|மின்கட்டணம்|பில்|சலான்|அபராதம்"
    r"|కేవైసీ|ఖాతా|బ్లాక్|అప్‌డేట్|నిలిపివేయ|విద్యుత్|బిల్లు|రిఫండ్|చలాన్|జరిమానా"
    r"|കെവൈസി|അക്കൗണ്ട്|ബ്ലോക്ക്|ലോക്ക്|അപ്‌ഡേറ്റ്|ബിൽ|റീഫണ്ട്|ചലാൻ|പിഴ"
    r"|કેવાયસી|ખાતું|બંધ|અપડેટ|બિલ|ચલણ"
    r"|ਕੇਵਾਈਸੀ|ਖਾਤਾ|ਬੰਦ|ਅੱਪਡੇਟ|ਬਿੱਲ|ਚਲਾਨ"
    r")",
    re.IGNORECASE,
)

# Parcel / customs / courier fee smishing lures
COURIER_LURE_RE = re.compile(
    r"(?:"
    r"\b(?:indiapost|india\s*post|speed\s*post|awb|parcel|shipment|consignment|customs|duty|clearance|redelivery|address\s*mismatch|undelivered|dhl|fedex|bluedart|delhivery|pay\s*(?:rs\.?|inr|₹)?\s*\d+|fee|processing\s*charge)\b"
    r"|ಪಾರ್ಸೆಲ್|ಕಸ್ಟಮ್ಸ್|ಅಂಚೆ|ವಿಳಾಸ|ಶುಲ್ಕ"
    r"|पार्सल|कस्टम्स|डाक|पता|शुल्क"
    r"|பார்சல்|சுங்கம்|தபால்|கட்டணம்"
    r"|పార్శిల్|కస్టమ్స్|పోస్ట్|రుసుము"
    r")",
    re.IGNORECASE,
)

# Banking / UPI rails
UPI_RE = re.compile(
    r"(?:"
    r"\b(?:upi|gpay|phonepe|paytm|bhim|qr|collect|@\w+|sbi|hdfc|icici|axis|pnb|bob|canara|bank|wallet)\b"
    r"|ಯುಪಿಐ|ಎಸ್‌ಬಿಐ|ಎಸ್ಬಿಐ|ಬ್ಯಾಂಕ್|ಪಾವತಿ|ರೀಫಂಡ್"
    r"|यूपीआई|एसबीआई|बैंक|भुगतान"
    r"|யுபிஐ|வங்கி"
    r"|యూపీఐ|బ్యాంక్"
    r"|യുപിഐ|ബാങ്ക്"
    r"|યુપીઆઈ|બેંક"
    r"|ਯੂਪੀਆਈ|ਬੈਂਕ"
    r")",
    re.IGNORECASE,
)

# Time-pressure / urgency
URGENCY_RE = re.compile(
    r"(?:"
    r"\b(?:urgent|immediately|today|tonight|within\s+\d+\s*(?:min|mins|hours?|hrs?)|turant|abhi|tatkal|fatafat|vegam|twaraga|alert|final\s*notice|last\s*chance)\b"
    r"|ಎಚ್ಚರಿಕೆ|ತಕ್ಷಣ|ಇಂದು|ಇಂದೇ|ರಾತ್ರಿ|ಈಗಲೇ|ಕೂಡಲೇ"
    r"|तुरंत|आज|चेतावनी|अभी|जल्दी"
    r"|உடனே|இன்று|எச்சரிக்கை"
    r"|వెంటనే|ఈరోజు|హెచ్చరిక"
    r"|ഉടൻ|ഇന്ന്|മുന്നറിയിപ്പ്"
    r"|તરત|આજે|ચેતવણી"
    r"|ਹੁਣੇ|ਅੱਜ|ਚੇਤਾਵਨੀ"
    r")",
    re.IGNORECASE,
)

# Commercial promotions, recharge packs, vouchers, opt-outs (English + Indic)
PROMO_RE = re.compile(
    r"(?:"
    r"\b(?:discount|off|sale|cashback|voucher|coupon|deal|offer|subscribe|unsubscribe|opt[\s-]?out|reply\s+stop|stop|win|winner|prize|lottery|jackpot|free\s+(?:entry|spin|gift|data)|recharge|loan\s+approved|credit\s+card\s+limit|emi)\b"
    r"|ಸೇಲ್|ರಿಯಾಯಿತಿ|ಆಫರ್|ರೀಚಾರ್ಜ್|ವೋಚರ್|ಉಚಿತ|ಡೇಟಾ|ನಿಯಮಗಳು|ಕೂಪನ್|ಕ್ಯಾಶ್‌ಬ್ಯಾಕ್|ನಿಲ್ಲಿಸಲು"
    r"|सेल|छूट|ऑफर|रिचार्ज|वाउचर|मुफ्त|डेटा|ऑनलाइन\s*शॉपिंग"
    r"|ஆஃபர்|தள்ளுபடி|ரீசார்ஜ்|இலவசம்"
    r"|ఆఫర్|తగ్గింపు|రీఛార్జ్|ఉచిత"
    r"|ഓഫർ|കിഴിവ്|റീചാർജ്|സൗജന്യം"
    r"|ઓફર|ડિસ્કાઉન્ટ|રિચાર્જ"
    r"|ਆਫਰ|ਛੋਟ|ਰੀਚਾਰਜ"
    r")",
    re.IGNORECASE,
)

MONEY_RE = re.compile(
    r"(?:rs\.?|inr|₹|\$)\s*\d[\d,]*(?:\.\d+)?|\b\d+\s*(?:gb|mb|lakh|lakhs|crore|k)\b",
    re.IGNORECASE,
)
SENDER_HEADER_RE = re.compile(
    r"^(?:sender|from|header)\s*[:=]\s*([A-Za-z0-9_-]{2,12})\b",
    re.IGNORECASE,
)
INDIC_SCRIPT_RE = re.compile(r"[\u0900-\u0D7F]")

FEATURE_NAMES: list[str] = [
    "char_len",
    "word_count",
    "digit_count",
    "uppercase_ratio",
    "special_char_ratio",
    "url_count",
    "phone_count",
    "otp_hits",
    "kyc_hits",
    "upi_hits",
    "urgency_hits",
    "money_hits",
    "co_occurrence_score",
    "sender_risk_score",
    "indic_script_ratio",
    "vader_compound",
    "vader_pos",
    "vader_neg",
]


@dataclass
class HandcraftedSmsExtractor:
    """Extracts lightweight SMS security, co-occurrence, sender, and sentiment features."""

    use_vader: bool = True

    def __post_init__(self) -> None:
        self._analyzer = SentimentIntensityAnalyzer() if self.use_vader else None

    def extract_signals_summary(self, text: str, sender_header: str | None = None) -> dict[str, float]:
        s = text or ""
        url_count = float(len(URL_RE.findall(s)))
        suspicious_domain_hits = float(len(SUSPICIOUS_DOMAIN_RE.findall(s)))
        phone_count = float(len(PHONE_RE.findall(s)))
        otp_hits = float(len(OTP_RE.findall(s)))
        kyc_hits = float(len(KYC_RE.findall(s)))
        courier_hits = float(len(COURIER_LURE_RE.findall(s)))
        upi_hits = float(len(UPI_RE.findall(s)))
        urgency_hits = float(len(URGENCY_RE.findall(s)))
        money_hits = float(len(MONEY_RE.findall(s)))
        promo_hits = float(len(PROMO_RE.findall(s)))

        active_risk_buckets = sum(
            1
            for x in (otp_hits, kyc_hits, courier_hits, upi_hits, urgency_hits, url_count)
            if x > 0
        )
        co_occurrence_score = float(active_risk_buckets) + (
            0.5 * url_count * (kyc_hits + courier_hits + upi_hits + otp_hits)
        )

        header_val = (sender_header or "").strip()
        if not header_val:
            m = SENDER_HEADER_RE.search(s)
            if m:
                header_val = m.group(1)

        sender_risk_score = 0.0
        if header_val:
            if re.fullmatch(r"\+?\d{8,15}", header_val):
                sender_risk_score = 1.0
            elif re.fullmatch(r"[A-Za-z]{2}-\d{4,6}", header_val):
                sender_risk_score = 0.2
            else:
                sender_risk_score = 0.5

        return {
            "url_count": url_count,
            "suspicious_domain_hits": suspicious_domain_hits,
            "phone_count": phone_count,
            "otp_hits": otp_hits,
            "kyc_hits": kyc_hits,
            "courier_hits": courier_hits,
            "upi_hits": upi_hits,
            "urgency_hits": urgency_hits,
            "money_hits": money_hits,
            "promo_hits": promo_hits,
            "co_occurrence_score": co_occurrence_score,
            "sender_risk_score": sender_risk_score,
        }

    def extract_one(self, text: str, sender_header: str | None = None) -> np.ndarray:
        s = text or ""
        char_len = float(len(s))
        words = s.split()
        word_count = float(len(words))
        digit_count = float(sum(ch.isdigit() for ch in s))

        letters = [ch for ch in s if ch.isalpha()]
        upper_count = sum(ch.isupper() for ch in letters)
        uppercase_ratio = float(upper_count / len(letters)) if letters else 0.0

        special_count = sum(not ch.isalnum() and not ch.isspace() for ch in s)
        special_char_ratio = float(special_count / char_len) if char_len > 0 else 0.0

        sig = self.extract_signals_summary(s, sender_header=sender_header)
        indic_chars = sum(1 for ch in s if INDIC_SCRIPT_RE.match(ch))
        indic_script_ratio = float(indic_chars / char_len) if char_len > 0 else 0.0

        if self._analyzer is not None and s.strip():
            scores = self._analyzer.polarity_scores(s)
            v_comp = float(scores.get("compound", 0.0))
            v_pos = float(scores.get("pos", 0.0))
            v_neg = float(scores.get("neg", 0.0))
        else:
            v_comp = 0.0
            v_pos = 0.0
            v_neg = 0.0

        return np.array(
            [
                char_len,
                word_count,
                digit_count,
                uppercase_ratio,
                special_char_ratio,
                sig["url_count"],
                sig["phone_count"],
                sig["otp_hits"],
                sig["kyc_hits"] + (0.5 * sig["courier_hits"]),
                sig["upi_hits"],
                sig["urgency_hits"],
                sig["money_hits"],
                sig["co_occurrence_score"],
                sig["sender_risk_score"],
                indic_script_ratio,
                v_comp,
                v_pos,
                v_neg,
            ],
            dtype=np.float32,
        )

    def transform(
        self,
        texts: Iterable[str],
        sender_headers: Iterable[str | None] | None = None,
    ) -> np.ndarray:
        text_list = list(texts)
        if sender_headers is None:
            rows = [self.extract_one(t, None) for t in text_list]
        else:
            rows = [self.extract_one(t, h) for t, h in zip(text_list, sender_headers)]
        if not rows:
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        return np.vstack(rows)