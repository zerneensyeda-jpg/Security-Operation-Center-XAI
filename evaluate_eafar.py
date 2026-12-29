
"""
XAI-SOC: Offline EAFAR Evaluation

Uses CICIDS2017, Random Forest and SHAP.
Creates a stratified 60/20/20 train/validation/test split.

Does NOT modify:
- app.py
- train_model.py
- threat_model.pkl
- model_metrics.json
- demo_events.csv

Run:
    python evaluate_eafar.py
"""

import os
import re
import sys
import glob
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from features import CLASS_NAMES, FEATURE_NAMES, RAW_COLUMNS


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_JSON = os.path.join(BASE_DIR, "eafar_evaluation.json")
OUTPUT_CSV = os.path.join(BASE_DIR, "eafar_test_results.csv")
OUTPUT_VALIDATION_CSV = os.path.join(
    BASE_DIR, "eafar_validation_results.csv"
)

MAX_ROWS_PER_FILE = 40_000
RANDOM_STATE = 42
SHAP_BATCH_SIZE = 500

# Candidate thresholds: validation data only
LOW_CONFIDENCE_GRID = [0.30, 0.40, 0.45]
WEAK_SUPPORT_GRID = [0.25, 0.35, 0.45]

MIN_ATTACK_RECALL = 0.99
MIN_SHAP_IMPACT = 0.05


def read_csv_safe(path):
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(
                path,
                skipinitialspace=True,
                encoding=encoding,
                low_memory=False
            )
        except UnicodeDecodeError:
            continue

    raise ValueError("Unsupported CSV encoding")


def clean_label(label):
    return re.sub(r"[^\x20-\x7E]+", "-", str(label)).strip()


def map_label(label):
    if label == "BENIGN":
        return 0

    if "Patator" in label or "Brute" in label:
        return 1

    if "PortScan" in label:
        return 2

    return 3


def find_csv_files():

    skip_dirs = {
        "venv", ".venv", "env",
        "site-packages", "node_modules",
        ".git", "__pycache__"
    }

    roots = (
        [os.path.abspath(sys.argv[1])]
        if len(sys.argv) > 1 else []
    ) + [BASE_DIR, os.getcwd()]

    for root in roots:

        if not os.path.isdir(root):
            continue

        files = glob.glob(
            os.path.join(root, "**", "*.csv"),
            recursive=True
        )

        files = [
            path for path in files
            if os.path.basename(path).lower() not in {
                "demo_events.csv",
                "eafar_test_results.csv",
                "eafar_validation_results.csv"
            }
            and not (
                skip_dirs
                & set(os.path.normpath(path).split(os.sep))
            )
        ]

        if files:
            print("Dataset folder:", root)
            return sorted(files)

    raise FileNotFoundError(
        "No CICIDS2017 CSV files found."
    )


def load_dataset():

    print("\n[1/6] Loading CICIDS2017 dataset...")

    csv_files = find_csv_files()

    print("CSV files found:", len(csv_files))

    required = list(RAW_COLUMNS) + ["Label"]

    frames = []

    for path in csv_files:

        filename = os.path.basename(path)

        try:

            part = read_csv_safe(path)

            part.columns = part.columns.str.strip()

            missing = [
                column for column in required
                if column not in part.columns
            ]

            if missing:
                print("Skipping:", filename, missing)
                continue

            part = part[required]

            if len(part) > MAX_ROWS_PER_FILE:

                part = part.sample(
                    n=MAX_ROWS_PER_FILE,
                    random_state=RANDOM_STATE
                )

            frames.append(part)

            print(
                f"Loaded {filename}: {len(part):,} rows"
            )

        except Exception as error:

            print(
                f"WARNING: Could not read {filename}: {error}"
            )

    if not frames:
        raise RuntimeError("No usable dataset files found.")

    df = pd.concat(frames, ignore_index=True)

    df = df.rename(columns=RAW_COLUMNS)

    print("\n[2/6] Cleaning dataset...")

    original_rows = len(df)

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(subset=FEATURE_NAMES)

    df["Label"] = df["Label"].apply(clean_label)

    df = df.drop_duplicates(
        subset=FEATURE_NAMES + ["Label"]
    ).reset_index(drop=True)

    for feature in FEATURE_NAMES:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=FEATURE_NAMES
    ).reset_index(drop=True)

    df["Threat_Label"] = df["Label"].apply(map_label)

    print(
        f"Removed {original_rows - len(df):,} invalid/duplicate rows."
    )

    print("Remaining rows:", f"{len(df):,}")

    for class_id, name in CLASS_NAMES.items():

        count = int(
            (df["Threat_Label"] == class_id).sum()
        )

        print(f"{name}: {count:,}")

    return df


def split_dataset(df):

    print("\n[3/6] Splitting dataset...")

    development, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["Threat_Label"]
    )

    train_df, validation_df = train_test_split(
        development,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=development["Threat_Label"]
    )

    print("Training:", f"{len(train_df):,}")
    print("Validation:", f"{len(validation_df):,}")
    print("Testing:", f"{len(test_df):,}")

    return train_df, validation_df, test_df


def train_model(train_df):

    print("\n[4/6] Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    start = time.time()

    model.fit(
        train_df[FEATURE_NAMES],
        train_df["Threat_Label"]
    )

    print(
        "Training completed in",
        round(time.time() - start, 1),
        "seconds"
    )

    return model


def get_shap_values(model, X, predictions):

    explainer = shap.TreeExplainer(model)

    result = np.zeros(
        (len(X), len(FEATURE_NAMES)),
        dtype=float
    )

    class_ids = list(model.classes_)

    print("Calculating SHAP values...")

    for start in range(0, len(X), SHAP_BATCH_SIZE):

        end = min(
            start + SHAP_BATCH_SIZE,
            len(X)
        )

        batch = X.iloc[start:end]

        raw = explainer.shap_values(
            batch,
            check_additivity=False
        )

        if isinstance(raw, list):

            arrays = [
                np.asarray(item)
                for item in raw
            ]

            for i, predicted_class in enumerate(
                predictions[start:end]
            ):

                class_index = class_ids.index(
                    int(predicted_class)
                )

                result[start + i] = arrays[
                    class_index
                ][i]

        else:

            arr = np.asarray(raw)

            if arr.ndim == 2:

                result[start:end] = arr

            elif arr.ndim == 3:

                for i, predicted_class in enumerate(
                    predictions[start:end]
                ):

                    class_index = class_ids.index(
                        int(predicted_class)
                    )

                    if (
                        arr.shape[0] == len(batch)
                        and arr.shape[1] == len(FEATURE_NAMES)
                    ):

                        result[start + i] = arr[
                            i, :, class_index
                        ]

                    elif (
                        arr.shape[0] == len(batch)
                        and arr.shape[2] == len(FEATURE_NAMES)
                    ):

                        result[start + i] = arr[
                            i, class_index, :
                        ]

                    else:

                        raise ValueError(
                            f"Unknown SHAP shape: {arr.shape}"
                        )

            else:

                raise ValueError(
                    f"Unknown SHAP dimensions: {arr.ndim}"
                )

        print(
            f"\rSHAP: {end:,}/{len(X):,}",
            end="",
            flush=True
        )

    print()

    return result

def get_signals(model, X):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    class_ids = list(model.classes_)

    confidence = np.array([
        probabilities[i, class_ids.index(int(predictions[i]))]
        for i in range(len(predictions))
    ])

    # Initialize SHAP matrix for all records.
    # Normal predictions remain zero because EAFAR
    # evaluates only predicted attack alerts.
    shap_matrix = np.zeros(
        (len(X), len(FEATURE_NAMES)),
        dtype=float
    )

    # Calculate SHAP only for predicted attacks.
    attack_mask = predictions != 0

    if np.any(attack_mask):

        attack_indices = np.where(attack_mask)[0]

        attack_X = X.iloc[attack_indices]

        attack_predictions = predictions[attack_indices]

        attack_shap = get_shap_values(
            model,
            attack_X,
            attack_predictions
        )

        shap_matrix[attack_indices] = attack_shap

    supporting_count = (
        shap_matrix >= MIN_SHAP_IMPACT
    ).sum(axis=1)

    positive_impact = np.where(
        shap_matrix >= MIN_SHAP_IMPACT,
        shap_matrix,
        0
    ).sum(axis=1)

    total_impact = np.abs(
        shap_matrix
    ).sum(axis=1)

    support_ratio = np.divide(
        positive_impact,
        total_impact,
        out=np.zeros_like(
            positive_impact,
            dtype=float
        ),
        where=total_impact > 0
    )

    return {
        "predictions": predictions.astype(int),
        "confidence": confidence,
        "supporting_count": supporting_count,
        "support_ratio": support_ratio,
        "shap_matrix": shap_matrix
    }

def apply_eafar(signals, low_confidence, weak_support):

    predictions = signals["predictions"]

    confidence = signals["confidence"]

    support_ratio = signals["support_ratio"]

    supporting_count = signals["supporting_count"]

    is_attack = predictions != 0

    # Same decision order as current eafar.py
    reassess = (
        is_attack
        & (
            (confidence < low_confidence)
            | (support_ratio < weak_support)
        )
    )

    retain = (
        is_attack
        & ~reassess
        & (confidence >= 0.80)
        & (support_ratio >= 0.65)
        & (supporting_count >= 2)
    )

    review = is_attack & ~reassess & ~retain

    # Offline candidate policy:
    # REASSESS alerts are withheld for measurement only.
    kept = retain | review

    return {
        "retain": retain,
        "review": review,
        "reassess": reassess,
        "kept": kept
    }


def calculate_metrics(y_true, predictions, kept=None):

    y_true = np.asarray(y_true, dtype=int)

    predictions = np.asarray(predictions, dtype=int)

    actual_attack = y_true != 0

    predicted_attack = predictions != 0

    if kept is None:

        kept = np.ones(
            len(y_true),
            dtype=bool
        )

    tp = int(np.sum(
        actual_attack & predicted_attack & kept
    ))

    fp = int(np.sum(
        ~actual_attack & predicted_attack & kept
    ))

    fn = int(np.sum(
        actual_attack & (~predicted_attack | ~kept)
    ))

    tn = int(np.sum(
        ~actual_attack & (~predicted_attack | ~kept)
    ))

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    fpr = (
        fp / (fp + tn)
        if fp + tn else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "alerts_withheld": int(
            np.sum(predicted_attack & ~kept)
        )
    }


def tune_thresholds(y_true, signals):

    print("\n[5/6] Tuning EAFAR on validation data...")

    candidates = []

    for low in LOW_CONFIDENCE_GRID:

        for weak in WEAK_SUPPORT_GRID:

            decisions = apply_eafar(
                signals,
                low,
                weak
            )

            metrics = calculate_metrics(
                y_true,
                signals["predictions"],
                decisions["kept"]
            )

            candidates.append({
                "low_confidence": low,
                "weak_support_ratio": weak,
                "metrics": metrics
            })

    eligible = [
        item for item in candidates
        if item["metrics"]["recall"] >= MIN_ATTACK_RECALL
    ]

    if eligible:

        best = min(
            eligible,
            key=lambda item: (
                item["metrics"]["FP"],
                -item["metrics"]["recall"],
                -item["metrics"]["precision"]
            )
        )

        note = (
            "Selected the candidate with the fewest remaining "
            "false positives while meeting the attack-recall target."
        )

    else:

        best = max(
            candidates,
            key=lambda item: (
                item["metrics"]["recall"],
                -item["metrics"]["FP"]
            )
        )

        note = (
            "No candidate achieved the required attack recall. "
            "The highest-recall candidate was selected. "
            "Do not deploy without further review."
        )

    print("Selected thresholds:")
    print("Low confidence:", best["low_confidence"])
    print("Weak support:", best["weak_support_ratio"])

    print("Validation attack recall:",
          f"{best['metrics']['recall']:.2%}")

    print(note)

    return best, note


def main():

    print("=" * 60)
    print("XAI-SOC — OFFLINE EAFAR EVALUATION")
    print("=" * 60)

    df = load_dataset()

    train_df, validation_df, test_df = split_dataset(df)

    model = train_model(train_df)

    print("\nCalculating validation signals...")

    validation_signals = get_signals(
        model,
        validation_df[FEATURE_NAMES]
    )

    best, selection_note = tune_thresholds(
        validation_df["Threat_Label"].to_numpy(),
        validation_signals
    )

    low = best["low_confidence"]
    weak = best["weak_support_ratio"]

    validation_decisions = apply_eafar(
        validation_signals,
        low,
        weak
    )

    print("\nEvaluating untouched test data...")

    test_signals = get_signals(
        model,
        test_df[FEATURE_NAMES]
    )

    decisions = apply_eafar(
        test_signals,
        low,
        weak
    )

    y_test = test_df["Threat_Label"].to_numpy()

    predictions = test_signals["predictions"]

    baseline = calculate_metrics(
        y_test,
        predictions
    )

    eafar_metrics = calculate_metrics(
        y_test,
        predictions,
        decisions["kept"]
    )

    benign_fp_removed = (
        baseline["FP"] - eafar_metrics["FP"]
    )

    fp_reduction = (
        benign_fp_removed / baseline["FP"]
        if baseline["FP"] else 0
    )

    genuine_attacks_withheld = (
        baseline["TP"] - eafar_metrics["TP"]
    )

    multiclass_report = classification_report(
        y_test,
        predictions,
        labels=list(CLASS_NAMES),
        target_names=[
            CLASS_NAMES[c]
            for c in CLASS_NAMES
        ],
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=list(CLASS_NAMES)
    )

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(
        "Model accuracy:",
        f"{accuracy_score(y_test, predictions):.2%}"
    )

    print("\nBASELINE:")
    print(json.dumps(baseline, indent=2))

    print("\nEAFAR CANDIDATE POLICY:")
    print(json.dumps(eafar_metrics, indent=2))

    print(
        "\nBenign false positives removed:",
        benign_fp_removed
    )

    print(
        "False-positive reduction:",
        f"{fp_reduction:.2%}"
    )

    print(
        "Genuine attacks withheld:",
        genuine_attacks_withheld
    )

        # Row-level validation results
    validation_results = validation_df[
        FEATURE_NAMES + ["Threat_Label", "Label"]
    ].copy()

    validation_results = validation_results.rename(columns={
        "Threat_Label": "actual_class",
        "Label": "raw_label"
    })

    validation_results["predicted_class"] = (
        validation_signals["predictions"]
    )

    validation_results["confidence"] = (
        validation_signals["confidence"]
    )

    validation_results["supporting_features"] = (
        validation_signals["supporting_count"]
    )

    validation_results["support_ratio"] = (
        validation_signals["support_ratio"]
    )

    for index, feature in enumerate(FEATURE_NAMES):
        validation_results[f"SHAP_{feature}"] = (
            validation_signals["shap_matrix"][:, index]
        )

    validation_results["eafar_decision"] = np.select(
        [
            validation_decisions["retain"],
            validation_decisions["review"],
            validation_decisions["reassess"]
        ],
        [
            "RETAIN",
            "REVIEW",
            "REASSESS"
        ],
        default="NOT_APPLICABLE"
    )

    validation_results["kept_by_candidate_policy"] = (
        validation_decisions["kept"]
    )

    validation_results.to_csv(
        OUTPUT_VALIDATION_CSV,
        index=False
    )

    print(
        "\nValidation results saved:",
        OUTPUT_VALIDATION_CSV
    )

    # Row-level test results
    results = test_df[
        FEATURE_NAMES + ["Threat_Label", "Label"]
    ].copy()

    results = results.rename(columns={
        "Threat_Label": "actual_class",
        "Label": "raw_label"
    })

    results["predicted_class"] = predictions

    results["confidence"] = test_signals["confidence"]

    results["supporting_features"] = (
        test_signals["supporting_count"]
    )

    results["support_ratio"] = (
        test_signals["support_ratio"]
    )

    for index, feature in enumerate(FEATURE_NAMES):
        results[f"SHAP_{feature}"] = test_signals["shap_matrix"][:, index]

    results["eafar_decision"] = np.select(
        [
            decisions["retain"],
            decisions["review"],
            decisions["reassess"]
        ],
        [
            "RETAIN",
            "REVIEW",
            "REASSESS"
        ],
        default="NOT_APPLICABLE"
    )

    results["kept_by_candidate_policy"] = (
        decisions["kept"]
    )

    results.to_csv(
        OUTPUT_CSV,
        index=False
    )

    output = {
        "generated_at": datetime.now().isoformat(),
        "dataset_rows": int(len(df)),
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(validation_df)),
            "test": int(len(test_df))
        },
        "selected_thresholds": {
            "low_confidence": low,
            "weak_support_ratio": weak
        },
        "selection_note": selection_note,
        "minimum_attack_recall_target": MIN_ATTACK_RECALL,
        "test_accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "test_multiclass_report": multiclass_report,
        "test_confusion_matrix": matrix.tolist(),
        "baseline": baseline,
        "eafar_candidate_policy": eafar_metrics,
        "benign_false_positives_removed": int(
            benign_fp_removed
        ),
        "false_positive_reduction": float(
            fp_reduction
        ),
        "genuine_attacks_withheld": int(
            genuine_attacks_withheld
        ),
        "note": (
            "Offline evaluation only. REASSESS alerts are withheld "
            "for measurement. The Flask application was not modified. "
            "Results apply to this CICIDS2017 split and do not alone "
            "establish real-world generalization."
        )
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=2
        )

    print("\n[6/6] Evaluation completed.")

    print("JSON report:", OUTPUT_JSON)
    print("CSV report:", OUTPUT_CSV)

    print("\nExisting project files were not modified.")


if __name__ == "__main__":

    main()
