from src.preprocessing.lang_router import LanguageRouter


def test_hinglish_and_kanglish_routing() -> None:
    router = LanguageRouter()
    hi_res = router.route("SBI Alert: Aapka KYC expire ho gaya hai, turant update karein.")
    kn_res = router.route("Nimma account block agide, KYC update madalu link click madi.")

    assert hi_res.codemix_dialect == "hinglish"
    assert kn_res.codemix_dialect == "kanglish"
    assert hi_res.bangla_blocked is False


def test_indic_script_routing() -> None:
    router = LanguageRouter()
    kn_script = router.route("ನಿಮ್ಮ ಬ್ಯಾಂಕ್ ಖಾತೆ ಸ್ಥಗಿತಗೊಂಡಿದೆ.")
    ta_script = router.route("உங்கள் வங்கி கணக்கு தற்காலிகமாக நிறுத்தப்பட்டுள்ளது.")

    assert kn_script.primary_script == "kannada"
    assert ta_script.primary_script == "tamil"