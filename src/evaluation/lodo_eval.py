from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier

from src.features.fusion_pipeline import HybridFeatureFusion
from src.models.train_fusion import LABEL_TO_ID, load_processed_data

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT / "artifacts"


def run_lodo(max_rows: int = 45000, svd_components: int = 64) -> list[dict[str, object]]:
    df = load_processed_data(max_rows=max_rows)
    sources = sorted(df["source"].unique().tolist())
    results: list[dict[str, object]] = []

    for held_out in sources:
        test_df = df[df["source"] == held_out]
        train_df = df[df["source"] != held_out]

        if test_df.empty or train_df["label_id"].nunique() < 2:
            continue

        # Cap train size per LODO fold for reasonable CPU time
        if len(train_df) > 24000:
            train_df = train_df.sample(n=24000, random_state=42)
        if len(test_df) > 6000:
            test_df = test_df.sample(n=6000, random_state=42)

        y_train = train_df["label_id"].to_numpy(dtype=int)
        y_test = test_df["label_id"].to_numpy(dtype=int)

        fusion = HybridFeatureFusion(
            word_max_features=6000,
            char_max_features=6000,
            svd_components=svd_components,
            use_smote_in_train=True,
            random_state=42,
        )
        X_train, y_train_bal = fusion.fit_transform_train(train_df["text"].astype(str).tolist(), y_train)
        X_test = fusion.transform(test_df["text"].astype(str).tolist())

        clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=15, early_stopping=True, random_state=42)
        clf.fit(X_train, y_train_bal)
        y_pred = clf.predict(X_test)

        present_labels = sorted(np.unique(np.concatenate([y_test, y_pred])).tolist())
        macro_f1 = float(f1_score(y_test, y_pred, labels=present_labels, average="macro", zero_division=0))

        smish_mask = y_test == LABEL_TO_ID["smishing"]
        if np.any(smish_mask):
            smish_fnr = float(np.mean(y_pred[smish_mask] != LABEL_TO_ID["smishing"]))
        else:
            smish_fnr = None

        results.append(
            {
                "held_out_source": held_out,
                "test_rows": int(len(test_df)),
                "macro_f1": round(macro_f1, 4),
                "smishing_fnr": round(smish_fnr, 4) if smish_fnr is not None else None,
            }
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Leave-One-Dataset-Out evaluation")
    parser.add_argument("--max-rows", type=int, default=45000)
    parser.add_argument("--svd-components", type=int, default=64)
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    results = run_lodo(max_rows=args.max_rows, svd_components=args.svd_components)
    out_path = ARTIFACTS_DIR / "lodo_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()