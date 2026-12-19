from __future__ import annotations

import re

# Lightweight, zero-dependency phonetic aid (UI/augmentation only; NOT a sole detector)
PHONETIC_HINTS: dict[str, str] = {
    "aapka": "your",
    "khata": "account",
    "turant": "immediately",
    "nimma": "your",
    "ungal": "your",
    "mee": "your",
    "ningalude": "your",
    "bhejo": "send",
    "madi": "do",
    "pannunga": "do",
    "cheyandi": "do",
}

TOKEN_SPLIT_RE = re.compile(r"(\s+)")


class OptionalTransliterationAid:
    def gloss_tokens(self, text: str) -> str:
        parts = TOKEN_SPLIT_RE.split(text or "")
        out: list[str] = []
        for p in parts:
            key = p.strip(".,!?:;\"'()[]{}").lower()
            if key in PHONETIC_HINTS:
                out.append(f"{p}[{PHONETIC_HINTS[key]}]")
            else:
                out.append(p)
        return "".join(out)