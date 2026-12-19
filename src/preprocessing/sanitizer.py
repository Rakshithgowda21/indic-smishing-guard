from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATTACKS_CONFIG = ROOT / "configs" / "attacks.json"

BANGLA_BLOCK_RE = re.compile(r"[\u0980-\u09FF]")
DEFAULT_ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad", "\u180e")
DEFAULT_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "і": "i", "с": "c", "х": "x", "у": "y",
    "Ａ": "A", "Ｂ": "B", "Ｃ": "C", "Ｅ": "E", "Ｉ": "I", "Ｏ": "O", "Ｐ": "P", "Ｓ": "S",
    "ａ": "a", "ｂ": "b", "ｃ": "c", "ｅ": "e", "ｉ": "i", "ｏ": "o", "ｐ": "p", "ｓ": "s",
}


@dataclass
class SanitizationReport:
    original_text: str
    sanitized_text: str
    zero_width_removed: int
    homoglyphs_folded: int
    urls_deobfuscated: int
    bangla_detected: bool


class TextSanitizer:
    def __init__(self, config_path: Path = ATTACKS_CONFIG) -> None:
        zero_width = list(DEFAULT_ZERO_WIDTH)
        homoglyphs = dict(DEFAULT_HOMOGLYPHS)
        url_schemes = {"hxxp://": "http://", "hxxps://": "https://"}

        if config_path.exists():
            data = json.loads(config_path.read_text(encoding="utf-8"))
            zero_width = data.get("zero_width_chars", zero_width)
            homoglyphs.update(data.get("homoglyph_map", {}))
            url_schemes.update(data.get("url_schemes", {}))

        self.zero_width_chars = tuple(zero_width)
        self.homoglyph_map = homoglyphs
        self.url_schemes = url_schemes

    def sanitize_with_report(self, text: str) -> SanitizationReport:
        original = text or ""
        bangla_detected = bool(BANGLA_BLOCK_RE.search(original))

        # 1. Strip zero-width & invisible characters
        zw_count = 0
        temp_chars: list[str] = []
        for ch in original:
            if ch in self.zero_width_chars:
                zw_count += 1
            else:
                temp_chars.append(ch)
        s = "".join(temp_chars)

        # 2. NFKC normalization
        s = unicodedata.normalize("NFKC", s)

        # 3. Fold homoglyphs / confusables
        hg_count = 0
        folded_chars: list[str] = []
        for ch in s:
            if ch in self.homoglyph_map:
                folded_chars.append(self.homoglyph_map[ch])
                hg_count += 1
            else:
                folded_chars.append(ch)
        s = "".join(folded_chars)

        # 4. De-obfuscate URLs (hxxp, [.], (.), dot, spaced slashes)
        url_ops = 0
        for bad, good in self.url_schemes.items():
            pattern = re.compile(re.escape(bad), flags=re.IGNORECASE)
            s, n = pattern.subn(good, s)
            url_ops += n

        s, n_bracket = re.subn(r"\[\s*\.\s*\]|\(\s*\.\s*\)|\{\s*\.\s*\}", ".", s)
        url_ops += n_bracket

        s, n_dot = re.subn(
            r"(?<=[a-zA-Z0-9])\s*(?:\[dot\]|\(dot\)|\s+dot\s+)\s*(?=[a-zA-Z0-9])",
            ".",
            s,
            flags=re.IGNORECASE,
        )
        url_ops += n_dot

        # 5. Collapse whitespace
        s = re.sub(r"\s+", " ", s).strip()

        return SanitizationReport(
            original_text=original,
            sanitized_text=s,
            zero_width_removed=zw_count,
            homoglyphs_folded=hg_count,
            urls_deobfuscated=url_ops,
            bangla_detected=bangla_detected,
        )

    def sanitize(self, text: str) -> str:
        return self.sanitize_with_report(text).sanitized_text