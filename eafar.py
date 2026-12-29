
"""
EAFAR: Explanation-Aware False Alarm Reduction
------------------------------------------------
Initial research implementation for XAI-SOC.

Evaluates:
1. Model prediction confidence
2. Positive SHAP contribution strength
3. Explanation support consistency

Decision categories:
- RETAIN
- REVIEW
- REASSESS

This module does not automatically discard alerts.
Thresholds are provisional and must be tuned using
validation data before experimental evaluation.
"""

import numpy as np


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

MIN_SHAP_IMPACT = 0.05

HIGH_CONFIDENCE = 0.80
LOW_CONFIDENCE = 0.45

STRONG_SUPPORT_RATIO = 0.65
WEAK_SUPPORT_RATIO = 0.35

MIN_SUPPORTING_FEATURES = 2


# ---------------------------------------------------------
# SHAP ANALYSIS
# ---------------------------------------------------------

def analyze_explanation(shap_values):
    """
    Analyze SHAP contributions for the predicted class.

    Returns:
        supporting_features
        positive_impact
        total_impact
        support_ratio
    """

    values = np.asarray(shap_values, dtype=float).flatten()

    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Invalid SHAP values supplied.")

    positive_values = values[values > 0]

    supporting_features = int(
        np.sum(positive_values >= MIN_SHAP_IMPACT)
    )

    positive_impact = float(np.sum(positive_values))
    total_impact = float(np.sum(np.abs(values)))

    support_ratio = (
        positive_impact / total_impact
        if total_impact > 0
        else 0.0
    )

    return {
        "supporting_features": supporting_features,
        "positive_impact": round(positive_impact, 4),
        "total_impact": round(total_impact, 4),
        "support_ratio": round(support_ratio, 4),
    }


# ---------------------------------------------------------
# EAFAR DECISION ENGINE
# ---------------------------------------------------------

def evaluate_alert(class_id, confidence, shap_values):
    """
    Evaluate a predicted threat using model confidence
    and SHAP explanation evidence.

    Args:
        class_id: Predicted class ID.
        confidence: Model prediction probability.
        shap_values: SHAP values for the predicted class.

    Returns:
        Dictionary containing EAFAR decision and evidence.
    """

    if class_id not in (0, 1, 2, 3):
        raise ValueError("Unknown prediction class.")

    if not np.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1.")

    # Normal predictions do not require threat-alert triage.
    if class_id == 0:
        return {
            "decision": "NOT_APPLICABLE",
            "score": 0.0,
            "reason": "The model classified this event as normal.",
            "evidence": None,
        }

    evidence = analyze_explanation(shap_values)

    support_ratio = evidence["support_ratio"]
    supporting_features = evidence["supporting_features"]

    # Initial conservative decision rules.
    if (
        confidence >= HIGH_CONFIDENCE
        and support_ratio >= STRONG_SUPPORT_RATIO
        and supporting_features >= MIN_SUPPORTING_FEATURES
    ):
        decision = "RETAIN"
        reason = (
            "The prediction has high confidence and "
            "sufficient positive explanation support."
        )

    elif (
        confidence < LOW_CONFIDENCE
        or support_ratio < WEAK_SUPPORT_RATIO
    ):
        decision = "REASSESS"
        reason = (
            "The prediction has weak confidence or "
            "insufficient positive explanation support."
        )

    else:
        decision = "REVIEW"
        reason = (
            "The prediction requires additional analyst "
            "validation before a final decision."
        )

    # Research score: a triage indicator, not a probability
    # that the alert is a false positive.
    score = (
        0.5 * confidence
        + 0.5 * support_ratio
    )

    return {
        "decision": decision,
        "score": round(float(score), 4),
        "reason": reason,
        "evidence": evidence,
    }
