from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "adversarial"

BANGLA_RE = re.compile(r"[\u0980-\u09FF]")

SEED_ROWS: list[dict[str, str]] = [
    # Hinglish / Hindi smishing
    ("smishing", "hinglish", "SBI Alert: Aapka KYC expire ho gaya hai. Turant update karein: http://sbi-kyc-verify.in"),
    ("smishing", "hinglish", "HDFC Bank: Rs 49,999 UPI mandate pending. Cancel karne ke liye OTP 482910 share na karein ya link kholein."),
    ("smishing", "hindi", "आपका बैंक खाता आज बंद हो जाएगा। तुरंत पैन लिंक करें: https://ind-bank-help.xyz"),
    ("smishing", "hinglish", "IndiaPost: Aapka parcel address galat hai. Rs 29 fee bharo: hxxp://indiapost-track[.]top"),
    ("smishing", "hinglish", "Electricity Board: Aaj raat 10 baje bijli kategi. Bill pay karein: http://bijli-update.co"),
    # Kanglish / Kannada smishing
    ("smishing", "kanglish", "KARNATAKA BANK: Nimma account block agide. KYC update madalu link click madi: http://kbl-verify.in"),
    ("smishing", "kannada", "ನಿಮ್ಮ ಬ್ಯಾಂಕ್ ಖಾತೆ ಸ್ಥಗಿತಗೊಂಡಿದೆ. ತಕ್ಷಣ OTP ಇಲ್ಲದೆ ಲಿಂಕ್ ತೆರೆಯಿರಿ: https://bank-kyc-alert.xyz"),
    ("smishing", "kanglish", "BESCOM alert: Pending bill idde, power cut agutte. Pay now: hxxp://bescom-pay[.]in"),
    # Tanglish / Tamil smishing
    ("smishing", "tanglish", "IOB Alert: Ungal account suspend aagivittathu. KYC verify panna link click pannunga: http://iob-kyc.in"),
    ("smishing", "tamil", "உங்கள் வங்கி கணக்கு தற்காலிகமாக நிறுத்தப்பட்டுள்ளது. உடனே இணைப்பை கிளிக் செய்யவும்: https://tn-bank-help.xyz"),
    # Tenglish / Telugu smishing
    ("smishing", "tenglish", "SBI Alert: Mee account block ayindi. KYC link open chesi verify cheyandi: http://sbi-update-ind.in"),
    ("smishing", "telugu", "మీ బ్యాంక్ ఖాతా నిలిపివేయబడింది. వెంటనే KYC పూర్తి చేయండి: https://ap-bank-verify.xyz"),
    # Manglish / Malayalam smishing
    ("smishing", "manglish", "Federal Bank: Ningalude account KYC pending aanu. Link click cheyyuka: http://fed-kyc.in"),
    ("smishing", "malayalam", "നിങ്ങളുടെ ബാങ്ക് അക്കൗണ്ട് ലോക്ക് ചെയ്തിരിക്കുന്നു. ഉടൻ ലിങ്ക് തുറക്കുക: https://kl-bank-check.xyz"),
    # Gujarati & Punjabi smishing
    ("smishing", "gujarati", "તમારું બેંક ખાતું બંધ થશે. તરત KYC અપડેટ કરો: https://gj-bank-kyc.in"),
    ("smishing", "punjabi", "ਤੁਹਾਡਾ ਬੈਂਕ ਖਾਤਾ ਬੰਦ ਹੋ ਜਾਵੇਗਾ। ਹੁਣੇ KYC ਅੱਪਡੇਟ ਕਰੋ: https://pb-bank-verify.xyz"),
    # Spam (promotional / lottery / loans, non-credential-harvesting)
    ("spam", "hinglish", "FREE Bumper Lottery! Jeeto Rs 10 Lakh cash prize. Reply WIN abhi."),
    ("spam", "kanglish", "Zero interest personal loan Rs 5 lakh approved! Call 9800011122 today."),
    ("spam", "tanglish", "Diwali mega sale 80% OFF on smart TVs! Shop now at retail-deals.example"),
    ("spam", "tenglish", "Unlimited OTT + 5G pack at Rs 99 only. Recharge before midnight."),
    ("spam", "manglish", "Flat 60% discount on gold coins this weekend. Visit showroom now."),
    # Ham (benign everyday messages)
    ("ham", "hinglish", "Bhai kal subah 8 baje college canteen mein milte hain, notes le aana."),
    ("ham", "hindi", "माँ ने पूछा है कि रात के खाने में क्या बनाना है।"),
    ("ham", "kanglish", "Manege hogtidini, 10 nimishadalli call madtini."),
    ("ham", "kannada", "ಇಂದು ಸಂಜೆ ಮಳೆ ಬರುವ ಸಾಧ್ಯತೆ ಇದೆ, ಛತ್ರಿ ತೆಗೆದುಕೊಂಡು ಹೋಗಿ."),
    ("ham", "tanglish", "Meeting 3pm ku shift pannittanga, laptop ready ah vachukonga."),
    ("ham", "tamil", "நாளை காலை 9 மணிக்கு வகுப்பு தொடங்குகிறது."),
    ("ham", "tenglish", "Repu morning 7 ki library ki veldam, nuvvu ready aa?"),
    ("ham", "telugu", "రేపు సాయంత్రం ఇంటికి వస్తాను, భోజనం సిద్ధంగా ఉంచు."),
    ("ham", "manglish", "Nale rathri train undu, ticket confirm aayi."),
    ("ham", "malayalam", "നാളെ രാവിലെ കാണാം, മറക്കരുത്."),
    ("ham", "gujarati", "કાલે સવારે 7 વાગ્યે મળીએ."),
    ("ham", "punjabi", "ਕੱਲ੍ਹ ਸ਼ਾਮ ਨੂੰ ਮਿਲਦੇ ਹਾਂ।"),
    ("ham", "english", "Your OTP for login is 839201. Do not share it with anyone."),
]

HOMOGLYPHS = {
    "a": "а",  # Cyrillic а
    "e": "е",  # Cyrillic е
    "o": "о",  # Cyrillic о
    "p": "р",  # Cyrillic р
    "i": "і",  # Cyrillic і
}


def perturb_text(text: str, rng: random.Random) -> str:
    chars = list(text)
    out: list[str] = []
    for ch in chars:
        low = ch.lower()
        if low in HOMOGLYPHS and rng.random() < 0.14:
            out.append(HOMOGLYPHS[low])
        else:
            out.append(ch)
        if rng.random() < 0.06:
            out.append("\u200b")  # zero-width space
    perturbed = "".join(out)
    perturbed = perturbed.replace("http://", "hxxp://").replace("https://", "hxxps://")
    perturbed = perturbed.replace(".in", "[.]in").replace(".xyz", "[.]xyz")
    return perturbed


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    seed_path = OUT_DIR / "indic_bootstrap.jsonl"
    adv_path = OUT_DIR / "adversarial_eval.jsonl"

    clean_records: list[dict[str, str]] = []
    adv_records: list[dict[str, str]] = []

    for idx, (label, lang, text) in enumerate(SEED_ROWS):
        if BANGLA_RE.search(text) or "bangla" in lang.lower() or "bengali" in lang.lower():
            continue
        rec = {
            "id": f"boot_{idx:04d}",
            "source": "bootstrap_indic",
            "label": label,
            "lang": lang,
            "text": text,
        }
        clean_records.append(rec)

        if label in ("smishing", "spam"):
            adv_records.append(
                {
                    "id": f"adv_{idx:04d}",
                    "source": "bootstrap_adversarial",
                    "label": label,
                    "lang": lang,
                    "base_text": text,
                    "text": perturb_text(text, rng),
                    "attack": "homoglyph_zwsp_url_obfuscation",
                }
            )

    with seed_path.open("w", encoding="utf-8") as f:
        for r in clean_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with adv_path.open("w", encoding="utf-8") as f:
        for r in adv_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(clean_records)} clean Indic rows -> {seed_path}")
    print(f"Wrote {len(adv_records)} adversarial rows -> {adv_path}")


if __name__ == "__main__":
    main()