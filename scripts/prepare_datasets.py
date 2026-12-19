from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ADV_DIR = ROOT / "data" / "adversarial"
OUT_DIR = ROOT / "data" / "processed"

BANGLA_SCRIPT_RE = re.compile(r"[\u0980-\u09FF]")
BANGLA_LABEL_TOKENS = ("bangla", "bengali", "bn_", "bn-")

TEXT_CANDIDATES = ("text", "message", "sms", "v2", "body", "content", "msg", "sentence")
LABEL_CANDIDATES = ("label", "category", "class", "v1", "target", "type", "tag")


def detect_columns(columns: Iterable[str]) -> tuple[str | None, str | None]:
    cols = list(columns)
    lower_map = {c.lower().strip(): c for c in cols}

    text_col = None
    for cand in TEXT_CANDIDATES:
        if cand in lower_map:
            text_col = lower_map[cand]
            break
    if text_col is None:
        for c in cols:
            if any(k in c.lower() for k in ("text", "message", "sms", "body", "content")):
                text_col = c
                break

    label_col = None
    for cand in LABEL_CANDIDATES:
        if cand in lower_map:
            label_col = lower_map[cand]
            break
    if label_col is None:
        for c in cols:
            if any(k in c.lower() for k in ("label", "class", "category", "type", "target")):
                label_col = c
                break

    return text_col, label_col


def normalize_label(raw_val: object) -> str | None:
    if raw_val is None:
        return None
    s = str(raw_val).strip().lower()
    if any(tok in s for tok in BANGLA_LABEL_TOKENS):
        return None
    if s in {"smishing", "phishing", "smish", "2"}:
        return "smishing"
    if s in {"spam", "promo", "promotional", "1"}:
        return "spam"
    if s in {"ham", "legitimate", "normal", "safe", "0"}:
        return "ham"
    if "smish" in s or "phish" in s:
        return "smishing"
    if "spam" in s:
        return "spam"
    if "ham" in s:
        return "ham"
    return None


def read_csv_auto(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="utf-8", errors="replace", low_memory=False)


def parse_tab_or_pipe_file(path: Path, source_name: str) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            if "\t" in line:
                parts = line.split("\t", 1)
                lbl = normalize_label(parts[0])
                txt = parts[1].strip()
                if lbl and txt:
                    rows.append({"source": source_name, "label": lbl, "text": txt})
            else:
                # SMSSmishCollection.txt often uses "SMISHING   <msg>" or "NORMAL   <msg>"
                m = re.match(r"^(smishing|phishing|spam|ham|normal)\s+(.+)$", line, flags=re.IGNORECASE)
                if m:
                    lbl = normalize_label(m.group(1))
                    txt = m.group(2).strip()
                    if lbl and txt:
                        rows.append({"source": source_name, "label": lbl, "text": txt})
    return pd.DataFrame(rows)


def filter_bangla(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if df.empty:
        return df, 0
    mask = df["text"].astype(str).str.contains(BANGLA_SCRIPT_RE, regex=True, na=False)
    dropped = int(mask.sum())
    return df.loc[~mask].copy(), dropped


def process_chunked_csv(path: Path, source_name: str, chunksize: int = 100_000) -> tuple[pd.DataFrame, int]:
    collected: list[pd.DataFrame] = []
    dropped_bangla_total = 0

    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            reader = pd.read_csv(path, encoding=enc, chunksize=chunksize, low_memory=False)
            for chunk in reader:
                text_col, label_col = detect_columns(chunk.columns)
                if text_col is None:
                    break
                sub = pd.DataFrame()
                sub["text"] = chunk[text_col].astype(str).str.strip()
                if label_col is not None:
                    sub["label"] = chunk[label_col].map(normalize_label)
                else:
                    sub["label"] = "ham"
                sub = sub.dropna(subset=["label"])
                sub = sub[sub["text"].str.len() > 0]
                sub, dropped = filter_bangla(sub)
                dropped_bangla_total += dropped
                sub["source"] = source_name
                collected.append(sub[["source", "label", "text"]])
            break
        except UnicodeDecodeError:
            collected.clear()
            continue

    if not collected:
        return pd.DataFrame(columns=["source", "label", "text"]), dropped_bangla_total
    return pd.concat(collected, ignore_index=True), dropped_bangla_total


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    stats: dict[str, dict[str, int]] = {}
    bangla_dropped_total = 0

    # 1. Tab/text files
    for fname in ("SMSSpamCollection", "SMSSmishCollection.txt"):
        fpath = RAW_DIR / fname
        if fpath.exists():
            df = parse_tab_or_pipe_file(fpath, fname)
            df, dropped = filter_bangla(df)
            bangla_dropped_total += dropped
            frames.append(df)
            stats[fname] = {"rows": len(df), "bangla_dropped": dropped}

    # 2. Standard CSV files
    for fname in ("Dataset_5971.csv", "spam.csv", "spam_ham_india.csv"):
        fpath = RAW_DIR / fname
        if fpath.exists():
            raw_df = read_csv_auto(fpath)
            text_col, label_col = detect_columns(raw_df.columns)
            if text_col is None:
                stats[fname] = {"rows": 0, "bangla_dropped": 0}
                continue
            df = pd.DataFrame()
            df["text"] = raw_df[text_col].astype(str).str.strip()
            df["label"] = raw_df[label_col].map(normalize_label) if label_col else "ham"
            df = df.dropna(subset=["label"])
            df = df[df["text"].str.len() > 0]
            df, dropped = filter_bangla(df)
            bangla_dropped_total += dropped
            df["source"] = fname
            df = df[["source", "label", "text"]]
            frames.append(df)
            stats[fname] = {"rows": len(df), "bangla_dropped": dropped}

    # 3. Large file streamed in chunks
    large_path = RAW_DIR / "final_dataset.csv"
    if large_path.exists():
        df_large, dropped = process_chunked_csv(large_path, "final_dataset.csv", chunksize=100_000)
        bangla_dropped_total += dropped
        frames.append(df_large)
        stats["final_dataset.csv"] = {"rows": len(df_large), "bangla_dropped": dropped}

    # 4. Bootstrap Indic JSONL
    boot_path = ADV_DIR / "indic_bootstrap.jsonl"
    if boot_path.exists():
        boot_rows = []
        with boot_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    lbl = normalize_label(obj.get("label"))
                    txt = str(obj.get("text", "")).strip()
                    if lbl and txt:
                        boot_rows.append({"source": "bootstrap_indic", "label": lbl, "text": txt})
        df_boot = pd.DataFrame(boot_rows)
        df_boot, dropped = filter_bangla(df_boot)
        bangla_dropped_total += dropped
        frames.append(df_boot)
        stats["indic_bootstrap.jsonl"] = {"rows": len(df_boot), "bangla_dropped": dropped}

    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["source", "label", "text"])
    before_dedup = len(merged)
    merged = merged.drop_duplicates(subset=["label", "text"]).reset_index(drop=True)

    out_parquet = OUT_DIR / "merged_sms.parquet"
    out_csv = OUT_DIR / "merged_sms.csv"
    out_summary = OUT_DIR / "dataset_summary.json"

    try:
        merged.to_parquet(out_parquet, index=False)
    except Exception:
        merged.to_csv(out_csv, index=False)

    summary = {
        "total_before_dedup": before_dedup,
        "total_after_dedup": len(merged),
        "bangla_dropped_total": bangla_dropped_total,
        "label_counts": merged["label"].value_counts().to_dict() if not merged.empty else {},
        "source_counts": merged["source"].value_counts().to_dict() if not merged.empty else {},
        "per_file": stats,
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()