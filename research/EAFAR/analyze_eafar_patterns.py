
"""
XAI-SOC: EAFAR Explanation Pattern Analysis

Compares RETAIN and REVIEW decisions:
- False-positive alerts
- Correctly detected genuine attacks

Uses validation data only.
Does not modify the model or application.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR, "eafar_validation_results.csv"
)

FEATURES = [
    "Destination_Port",
    "Flow_Duration",
    "Fwd_Packets",
    "Bwd_Packets",
    "Flow_Bytes_per_s",
    "Flow_Packets_per_s",
    "SYN_Flag_Count",
    "Avg_Packet_Size"
]


def analyze_group(df, decision):

    subset = df[df["eafar_decision"] == decision]

    fp = subset[
        (subset["actual_class"] == 0) &
        (subset["predicted_class"] != 0)
    ]

    tp = subset[
        (subset["actual_class"] != 0) &
        (subset["predicted_class"] != 0)
    ]

    print(f"\n{decision}")
    print("-" * 65)
    print(f"False positives: {len(fp)}")
    print(f"Genuine attacks: {len(tp)}")

    results = []

    for feature in FEATURES:

        column = f"SHAP_{feature}"

        fp_values = pd.to_numeric(
            fp[column], errors="coerce"
        ).dropna().abs()

        tp_values = pd.to_numeric(
            tp[column], errors="coerce"
        ).dropna().abs()

        if len(fp_values) == 0 or len(tp_values) == 0:
            continue

        test = mannwhitneyu(
            fp_values,
            tp_values,
            alternative="two-sided"
        )

        n1 = len(fp_values)
        n2 = len(tp_values)

        effect = 1 - (2 * test.statistic / (n1 * n2))

        results.append({
            "Decision": decision,
            "Feature": feature,
            "FP_Count": n1,
            "TP_Count": n2,
            "FP_Mean_Abs_SHAP": fp_values.mean(),
            "TP_Mean_Abs_SHAP": tp_values.mean(),
            "FP_Median_Abs_SHAP": fp_values.median(),
            "TP_Median_Abs_SHAP": tp_values.median(),
            "Mean_Difference_TP_minus_FP":
                tp_values.mean() - fp_values.mean(),
            "Rank_Biserial_Effect": effect,
            "Mann_Whitney_P": test.pvalue
        })

    return results


def main():

    print("\n" + "=" * 70)
    print("EAFAR RETAIN AND REVIEW FEATURE ANALYSIS")
    print("=" * 70)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = [
        "actual_class",
        "predicted_class",
        "eafar_decision"
    ] + [
        f"SHAP_{feature}" for feature in FEATURES
    ]

    missing = [
        col for col in required if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    all_results = []

    for decision in ["RETAIN", "REVIEW"]:
        all_results.extend(
            analyze_group(df, decision)
        )

    result_df = pd.DataFrame(all_results)

    if result_df.empty:
        raise ValueError("No valid comparison results found.")

    # Bonferroni correction across 16 feature comparisons
    number_of_tests = len(result_df)

    result_df["Adjusted_P"] = np.minimum(
        result_df["Mann_Whitney_P"] * number_of_tests,
        1.0
    )

    result_df["Significant_0_05"] = (
        result_df["Adjusted_P"] < 0.05
    )

    numeric_columns = result_df.select_dtypes(
        include="number"
    ).columns

    result_df[numeric_columns] = (
        result_df[numeric_columns].round(6)
    )

    output_csv = os.path.join(
        BASE_DIR, "eafar_retain_review_analysis.csv"
    )

    output_txt = os.path.join(
        BASE_DIR, "eafar_retain_review_analysis.txt"
    )

    result_df.to_csv(output_csv, index=False)

    with open(output_txt, "w", encoding="utf-8") as file:
        file.write(
            "EAFAR RETAIN AND REVIEW FEATURE ANALYSIS\n"
        )
        file.write("=" * 70 + "\n\n")
        file.write(result_df.to_string(index=False))
        file.write("\n")

    print("\nFEATURE COMPARISON")
    print("=" * 70)
    print(result_df.to_string(index=False))

    print("\nFiles saved:")
    print(output_csv)
    print(output_txt)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
