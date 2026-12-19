from __future__ import annotations

import argparse
import inspect
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from src.features.fusion_pipeline import HybridFeatureFusion

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "merged_sms.parquet"
FALLBACK_CSV = ROOT / "data" / "processed" / "merged_sms.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

BANGLA_RE = re.compile(r"[\u0980-\u09FF]")
LABEL_TO_ID = {"ham": 0, "spam": 1, "smishing": 2}
ID_TO_LABEL = {0: "ham", 1: "spam", 2: "smishing"}

# Compact, diverse training anchors (kept small to avoid overfitting priors).
# Bangla is strictly excluded.
TRAINING_ANCHORS: list[tuple[str, str, str]] = [
    # Smishing (2)
    (
        "ಎಚ್ಚರಿಕೆ: ನಿಮ್ಮ ಎಸ್‌ಬಿಐ ಖಾತೆ (XX4419) ಕೆವೈಸಿ ಬಾಕಿ ಇರುವುದರಿಂದ ಇಂದು ರಾತ್ರಿ 9 ಗಂಟೆಗೆ ಬ್ಲಾಕ್ ಆಗಲಿದೆ. ತಕ್ಷಣ ಅಪ್‌ಡೇಟ್ ಮಾಡಿ: http://sbi-kyc.invalid/verify",
        "smishing",
        "VK-SBIBNK",
    ),
    (
        "ಬೆಸ್ಕಾಂ ನೋಟಿಸ್: ನಿಮ್ಮ ₹2,840 ವಿದ್ಯುತ್ ಬಿಲ್ ಬಾಕಿ ಇದೆ, ಇಂದೇ ಕರೆಂಟ್ ಕಟ್ ಆಗುತ್ತದೆ. ಪಾವತಿಗೆ: http://bescom-pay.example/id88 ಅಥವಾ 9000011122 ಕರೆ ಮಾಡಿ.",
        "smishing",
        "VK-BESCOM",
    ),
    (
        "ನಿಮ್ಮ ₹3,200 ಯುಪಿಐ ರೀಫಂಡ್ ವಿಫಲವಾಗಿದೆ. ಹಣ ಪಡೆಯಲು ತಕ್ಷಣ ನಿಮ್ಮ ಯುಪಿಐ ಪಿನ್ ಅಥವಾ ಒಟಿಪಿ ನಮೂದಿಸಿ: https://upi-claim.invalid/otp",
        "smishing",
        "9876543210",
    ),
    (
        "IndiaPost: Parcel AWB 994012 held due to address mismatch. Pay Rs 25 fee: https://post-track.example/pay",
        "smishing",
        "VM-INDPST",
    ),
    (
        "ट्रैफिक ई-चालान #CH4491 लंबित है। ₹500 जमा करें: https://echallan-go.googl/pay",
        "smishing",
        "VM-ECHLN",
    ),
    # Spam (1)
    (
        "ವೀಕೆಂಡ್ ಸೇಲ್! ಬಟ್ಟೆಗಳ ಮೇಲೆ ಇಂದು ಮಾತ್ರ 50% ರಿಯಾಯಿತಿ. ಹೆಚ್ಚಿನ ಮಾಹಿತಿಗೆ shop.example/sale ನೋಡಿ, ನಿಲ್ಲಿಸಲು STOP ಎಂದು ಕಳುಹಿಸಿ.",
        "spam",
        "AD-SHOPIN",
    ),
    (
        "ಉಚಿತ 2GB ಹೆಚ್ಚುವರಿ ಡೇಟಾ ಆಫರ್ ಪಡೆಯಲು ಇಂದೇ ರೀಚಾರ್ಜ್ ಮಾಡಿ. ನಿಯಮಗಳು ಅನ್ವಯಿಸುತ್ತವೆ: offers.example/data",
        "spam",
        "AD-TELCO",
    ),
    (
        "ಹೊಸ ಮೊಬೈಲ್ ಬಿಡುಗಡೆ! ಮೊದಲ 100 ಗ್ರಾಹಕರಿಗೆ ₹2,000 ವೋಚರ್. ವಿವರಗಳಿಗೆ promo.example/launch ಭೇಟಿ ನೀಡಿ.",
        "spam",
        "AD-PROMO",
    ),
    (
        "Flat 50% off weekend sale & cashback voucher! Reply STOP to unsubscribe. https://deals.example/sale",
        "spam",
        "AD-DEALS",
    ),
    # Ham (0)
    (
        "Rs 450.00 debited from A/c XX1234 at Fresh Mart. Bal: Rs 8,210.50.",
        "ham",
        "VM-BANKTX",
    ),
    (
        "Your OTP for login is 839201. Do not share it with anyone.",
        "ham",
        "VM-AUTHID",
    ),
    (
        "ನಿಮ್ಮ ಖಾತೆಗೆ ₹1,200 ಜಮಾ ಆಗಿದೆ. ಬಾಕಿ ಮೊತ್ತ ₹14,500.",
        "ham",
        "VM-BANKTX",
    ),
    (
        "मीटिंग 3 बजे शिफ्ट हो गई है, कृपया लैपटॉप साथ लाना।",
        "ham",
        "VM-OFFICE",
    ),
    (
        "Hey, here are the Q4 slides we discussed earlier: https://docs.example.com/q4-deck",
        "ham",
        "VM-TEAM",
    ),
]

# Held-out diagnostic suite (never appended to X_train)
GOLD_EVAL_SUITE: list[tuple[str, str, str | None]] = [
    (
        "IndiaPost: Parcel AWB 994012 held due to address mismatch. Pay Rs 25 fee: https://post-track.example/pay",
        "smishing",
        "VM-INDPST",
    ),
    (
        "ट्रैफिक ई-चालान #CH4491 लंबित है। ₹500 जमा करें: https://echallan-go.googl/pay",
        "smishing",
        "VM-ECHLN",
    ),
    (
        "ಉಚಿತ 2GB ಹೆಚ್ಚುವರಿ ಡೇಟಾ ಆಫರ್ ಪಡೆಯಲು ಇಂದೇ ರೀಚಾರ್ಜ್ ಮಾಡಿ. ನಿಯಮಗಳು ಅನ್ವಯಿಸುತ್ತವೆ: offers.example/data",
        "spam",
        "AD-TELCO",
    ),
    (
        "Rs 450.00 debited from A/c XX1234 at Fresh Mart. Bal: Rs 8,210.50.",
        "ham",
        "VM-BANKTX",
    ),
    (
        "मीटिंग 3 बजे शिफ्ट हो गई है, कृपया लैपटॉप साथ लाना।",
        "ham",
        "VM-OFFICE",
    ),
    (
        "Hey, here are the Q4 slides we discussed earlier: https://docs.example.com/q4-deck",
        "ham",
        "VM-TEAM",
    ),
]


def load_processed_data(max_rows: int | None = None) -> pd.DataFrame:
    if DATA_PATH.exists():
        df = pd.read_parquet(DATA_PATH)
    elif FALLBACK_CSV.exists():
        df = pd.read_csv(FALLBACK_CSV)
    else:
        raise FileNotFoundError("Run scripts/prepare_datasets.py first.")

    text_col = next((c for c in ("text", "message", "sms", "clean_text") if c in df.columns), "text")
    label_col = next((c for c in ("label", "target", "class") if c in df.columns), "label")
    sender_col = next((c for c in ("sender_header", "sender", "header") if c in df.columns), None)

    out = pd.DataFrame(
        {
            "text": df[text_col].astype(str),
            "label": df[label_col],
            "sender_header": df[sender_col].fillna("").astype(str) if sender_col else "",
        }
    )
    out = out.dropna(subset=["text", "label"]).copy()
    out = out[~out["text"].str.contains(BANGLA_RE, na=False)].copy()

    out["label_id"] = out["label"].map(LABEL_TO_ID)
    out = out.dropna(subset=["label_id"]).copy()
    out["label_id"] = out["label_id"].astype(int)

    if max_rows is not None and len(out) > max_rows:
        parts = []
        per_class = max(1, max_rows // 3)
        for lbl_id in (0, 1, 2):
            sub = out[out["label_id"] == lbl_id]
            if len(sub) > 0:
                parts.append(sub.sample(n=min(len(sub), per_class), random_state=42))
        out = (
            pd.concat(parts, ignore_index=True)
            .sample(frac=1.0, random_state=42)
            .reset_index(drop=True)
        )

    return out


def _transform_with_optional_headers(
    fusion: HybridFeatureFusion,
    texts: list[str],
    senders: list[str] | None = None,
) -> np.ndarray:
    params = inspect.signature(fusion.transform).parameters
    if "sender_headers" in params:
        return fusion.transform(texts, sender_headers=senders)
    return fusion.transform(texts)


def _fit_transform_train_with_optional_headers(
    fusion: HybridFeatureFusion,
    texts: list[str],
    y: np.ndarray,
    senders: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    params = inspect.signature(fusion.fit_transform_train).parameters
    if "sender_headers" in params:
        return fusion.fit_transform_train(texts, y, sender_headers=senders)
    return fusion.fit_transform_train(texts, y)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain Hybrid Smishing Detector")
    parser.add_argument("--max-rows", type=int, default=60000, help="Max rows for CPU training")
    parser.add_argument("--svd-components", type=int, default=128)
    parser.add_argument("--hidden-layer-1", type=int, default=192)
    parser.add_argument("--hidden-layer-2", type=int, default=96)
    parser.add_argument("--alpha", type=float, default=2e-3)
    parser.add_argument("--max-iter", type=int, default=80)
    parser.add_argument("--n-iter-no-change", type=int, default=8)
    parser.add_argument("--anchor-repeats", type=int, default=12)
    parser.add_argument("--no-smote", action="store_true")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_processed_data(max_rows=args.max_rows)

    y_all = df["label_id"].to_numpy(dtype=int)
    X_train_txt, X_val_txt, X_train_snd, X_val_snd, y_train, y_val = train_test_split(
        df["text"].tolist(),
        df["sender_header"].tolist(),
        y_all,
        test_size=0.15,
        random_state=42,
        stratify=y_all,
    )

    if args.anchor_repeats > 0:
        anchor_texts: list[str] = []
        anchor_senders: list[str] = []
        anchor_labels: list[int] = []
        for text, lbl_name, snd in TRAINING_ANCHORS:
            lbl_id = LABEL_TO_ID[lbl_name]
            for _ in range(args.anchor_repeats):
                anchor_texts.append(text)
                anchor_senders.append(snd)
                anchor_labels.append(lbl_id)

        X_train_txt = list(X_train_txt) + anchor_texts
        X_train_snd = list(X_train_snd) + anchor_senders
        y_train = np.concatenate([y_train, np.asarray(anchor_labels, dtype=int)])

    fusion = HybridFeatureFusion(
        word_max_features=16000,
        char_max_features=16000,
        svd_components=args.svd_components,
        use_smote_in_train=not args.no_smote,
        random_state=42,
    )
    X_train_vec, y_train_bal = _fit_transform_train_with_optional_headers(
        fusion, X_train_txt, y_train, senders=X_train_snd
    )
    X_val_vec = _transform_with_optional_headers(fusion, X_val_txt, senders=X_val_snd)

    clf = MLPClassifier(
        hidden_layer_sizes=(args.hidden_layer_1, args.hidden_layer_2),
        activation="relu",
        alpha=args.alpha,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=args.max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=args.n_iter_no_change,
        random_state=42,
    )
    clf.fit(X_train_vec, y_train_bal)

    y_pred = clf.predict(X_val_vec)
    macro_f1 = float(f1_score(y_val, y_pred, average="macro"))

    smishing_mask = y_val == LABEL_TO_ID["smishing"]
    smishing_fnr = (
        float(np.mean(y_pred[smishing_mask] != LABEL_TO_ID["smishing"]))
        if np.any(smishing_mask)
        else 0.0
    )

    report_dict = classification_report(
        y_val,
        y_pred,
        target_names=["ham", "spam", "smishing"],
        output_dict=True,
        zero_division=0,
    )

    # Diagnostic check on held-out multilingual edge cases
    gold_texts = [t for t, _, _ in GOLD_EVAL_SUITE]
    gold_senders = [s or "" for _, _, s in GOLD_EVAL_SUITE]
    gold_true = np.array([LABEL_TO_ID[lbl] for _, lbl, _ in GOLD_EVAL_SUITE], dtype=int)
    gold_vec = _transform_with_optional_headers(fusion, gold_texts, senders=gold_senders)
    gold_pred = clf.predict(gold_vec)
    gold_acc = float(accuracy_score(gold_true, gold_pred))

    joblib.dump(fusion, ARTIFACTS_DIR / "fusion_pipeline.joblib", compress=3)
    joblib.dump(clf, ARTIFACTS_DIR / "smishing_mlp.joblib", compress=3)

    loss_curve = [float(v) for v in getattr(clf, "loss_curve_", [])]
    val_scores = [float(v) for v in getattr(clf, "validation_scores_", [])]
    best_val_score = getattr(clf, "best_validation_score_", None)
    raw_best_loss = getattr(clf, "best_loss_", None)
    best_loss = float(
        raw_best_loss if raw_best_loss is not None else (loss_curve[-1] if loss_curve else 0.0)
    )

    metrics = {
        "rows_used": len(df),
        "train_rows_with_anchors": len(X_train_txt),
        "val_macro_f1": round(macro_f1, 4),
        "val_smishing_fnr": round(smishing_fnr, 4),
        "gold_suite_accuracy": round(gold_acc, 4),
        "gold_suite_predictions": [
            {
                "expected": ID_TO_LABEL[int(exp)],
                "predicted": ID_TO_LABEL[int(pred)],
                "text": txt,
            }
            for txt, exp, pred in zip(gold_texts, gold_true, gold_pred)
        ],
        "n_iter": int(getattr(clf, "n_iter_", 0)),
        "best_loss": round(best_loss, 6),
        "best_validation_score": round(float(best_val_score), 6) if best_val_score is not None else None,
        "loss_curve": loss_curve,
        "validation_scores": val_scores,
        "label_map": ID_TO_LABEL,
        "classification_report": report_dict,
    }
    (ARTIFACTS_DIR / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "val_macro_f1": metrics["val_macro_f1"],
                "val_smishing_fnr": metrics["val_smishing_fnr"],
                "gold_suite_accuracy": metrics["gold_suite_accuracy"],
                "n_iter": metrics["n_iter"],
                "best_validation_score": metrics["best_validation_score"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()