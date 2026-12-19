from src.preprocessing.sanitizer import TextSanitizer


def test_zero_width_and_homoglyphs() -> None:
    sanitizer = TextSanitizer()
    attack = "S\u200bBI аlеrt: updаtе KYC at hxxps://sbi-kyc[.]in"
    report = sanitizer.sanitize_with_report(attack)

    assert "\u200b" not in report.sanitized_text
    assert report.zero_width_removed >= 1
    assert report.homoglyphs_folded >= 2
    assert report.urls_deobfuscated >= 2
    assert "https://sbi-kyc.in" in report.sanitized_text
    assert report.bangla_detected is False


def test_bangla_flag_detected() -> None:
    sanitizer = TextSanitizer()
    report = sanitizer.sanitize_with_report("আপনার অ্যাকাউন্ট বন্ধ হবে")
    assert report.bangla_detected is True