from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score

from src.models.train_fusion import LABEL_TO_ID

ROOT = Path(__file__).resolve().parents[2]
ADV_PATH = ROOT / "data" / "adversarial" / "adversarial_eval.jsonl"
ARTIFACTS_DIR = ROOT / "artifacts"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate adversarial robustness")
    args = parser.parse_args()

    fusion_path = ARTIFACTS_DIR / "fusion_pipeline.joblib"
    model_path = ARTIFACTS_DIR / "smishing_mlp.joblib"
    if not fusion_path.exists() or not model_path.exists():
        raise FileNotFoundError("Train the model first via python -m src.models.train_fusion")
    if not ADV_PATH.exists():
        raise FileNotFoundError("Run scripts/bootstrap_indic_data.py first.")

    fusion = joblib.load(fusion_path)
    clf = joblib.load(model_path)

    clean_texts: list[str] = []
    adv_texts: list[str] = []
    labels: list[int] = []

    with ADV_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            lbl = LABEL_TO_ID.get(row.get("label", ""))
            if lbl is None:
                continue
            clean_texts.append(str(row.get("base_text", row["text"])))
            adv_texts.append(str(row["text"]))
            labels.append(lbl)

    y_true = np.array(labels, dtype=int)
    pred_clean = clf.predict(fusion.transform(clean_texts))
    pred_adv = clf.predict(fusion.transform(adv_texts))

    clean_acc = float(accuracy_score(y_true, pred_clean))
    adv_acc = float(accuracy_score(y_true, pred_adv))
    consistency = float(np.mean(pred_clean == pred_adv))

    smish_mask = y_true == LABEL_TO_ID["smishing"]
    clean_fnr = float(np.mean(pred_clean[smish_mask] != LABEL_TO_ID["smishing"])) if np.any(smish_mask) else 0.0
    adv_fnr = float(np.mean(pred_adv[smish_mask] != LABEL_TO_ID["smishing"])) if np.any(smish_mask) else 0.0

    summary = {
        "samples": int(len(y_true)),
        "clean_accuracy": round(clean_acc, 4),
        "adversarial_accuracy": round(adv_acc, 4),
        "prediction_consistency": round(consistency, 4),
        "clean_smishing_fnr": round(clean_fnr, 4),
        "adversarial_smishing_fnr": round(adv_fnr, 4),
    }
    (ARTIFACTS_DIR / "robustness_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()