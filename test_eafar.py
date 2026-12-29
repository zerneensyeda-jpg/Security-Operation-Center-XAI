
import pytest

from eafar import evaluate_alert


def test_retain_decision():
    result = evaluate_alert(
        class_id=1,
        confidence=0.90,
        shap_values=[0.10, 0.12]
    )

    assert result["decision"] == "RETAIN"


def test_review_decision():
    result = evaluate_alert(
        class_id=1,
        confidence=0.60,
        shap_values=[0.10, -0.10]
    )

    assert result["decision"] == "REVIEW"


def test_reassess_decision():
    result = evaluate_alert(
        class_id=1,
        confidence=0.30,
        shap_values=[0.10, 0.10]
    )

    assert result["decision"] == "REASSESS"


def test_normal_activity():
    result = evaluate_alert(
        class_id=0,
        confidence=0.95,
        shap_values=[0.10, 0.10]
    )

    assert result["decision"] == "NOT_APPLICABLE"


def test_invalid_class_id():
    with pytest.raises(ValueError):
        evaluate_alert(
            class_id=5,
            confidence=0.90,
            shap_values=[0.10, 0.10]
        )


def test_invalid_confidence():
    with pytest.raises(ValueError):
        evaluate_alert(
            class_id=1,
            confidence=1.5,
            shap_values=[0.10, 0.10]
        )


def test_invalid_shap_values():
    with pytest.raises(ValueError):
        evaluate_alert(
            class_id=1,
            confidence=0.90,
            shap_values=[float("nan")]
        )
