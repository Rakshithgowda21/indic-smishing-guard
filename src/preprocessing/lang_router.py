from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANG_CONFIG = ROOT / "configs" / "languages.json"

BANGLA_RE = re.compile(r"[\u0980-\u09FF]")
TOKEN_RE = re.compile(r"[a-zA-Z]+")


@dataclass
class LanguageRouteResult:
    primary_script: str
    codemix_dialect: str | None
    script_counts: dict[str, int]
    bangla_blocked: bool


class LanguageRouter:
    def __init__(self, config_path: Path = LANG_CONFIG) -> None:
        self.scripts: dict[str, tuple[int, int]] = {
            "devanagari": (2304, 2431),
            "gurmukhi": (2560, 2687),
            "gujarati": (2688, 2815),
            "tamil": (2944, 3071),
            "telugu": (3072, 3199),
            "kannada": (3200, 3327),
            "malayalam": (3328, 3455),
        }
        self.lexicons: dict[str, set[str]] = {}

        if config_path.exists():
            data = json.loads(config_path.read_text(encoding="utf-8"))
            raw_scripts = data.get("supported_scripts", {})
            if raw_scripts:
                self.scripts = {k: (int(v[0]), int(v[1])) for k, v in raw_scripts.items()}
            raw_lex = data.get("codemix_lexicons", {})
            self.lexicons = {k: {w.lower() for w in v} for k, v in raw_lex.items()}

    def route(self, text: str) -> LanguageRouteResult:
        s = text or ""
        bangla_blocked = bool(BANGLA_RE.search(s))

        counts: dict[str, int] = {k: 0 for k in self.scripts}
        latin_chars = 0

        for ch in s:
            cp = ord(ch)
            if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                latin_chars += 1
                continue
            for name, (start, end) in self.scripts.items():
                if start <= cp <= end:
                    counts[name] += 1
                    break

        active_counts = {k: v for k, v in counts.items() if v > 0}
        if active_counts:
            primary_script = max(active_counts.items(), key=lambda kv: kv[1])[0]
        elif latin_chars > 0:
            primary_script = "latin"
        else:
            primary_script = "other"

        tokens = {t.lower() for t in TOKEN_RE.findall(s)}
        dialect_scores: dict[str, int] = {}
        for dialect, lexicon in self.lexicons.items():
            overlap = len(tokens.intersection(lexicon))
            if overlap > 0:
                dialect_scores[dialect] = overlap

        codemix_dialect = (
            max(dialect_scores.items(), key=lambda kv: kv[1])[0]
            if dialect_scores
            else None
        )

        if primary_script == "latin" and codemix_dialect:
            primary_script = f"codemix_{codemix_dialect}"

        return LanguageRouteResult(
            primary_script=primary_script,
            codemix_dialect=codemix_dialect,
            script_counts=active_counts,
            bangla_blocked=bangla_blocked,
        )