from menuqa.harness.metrics import compute_metrics, confusion
from menuqa.rules import RULES


def row(expected, violated="", approved=True, rules=None, error=None):
    return {"file": "a.jpg", "category": "pizza", "expected": expected,
            "violated_rule": violated, "approved": approved, "rules": rules, "error": error}


def test_confusion_counts_and_rates():
    c = confusion([True, True, False, False, True], [True, False, False, True, True])
    assert (c.tp, c.fn, c.tn, c.fp) == (2, 1, 1, 1)
    assert c.accuracy == 0.6 and c.precision == 2/3 and c.recall == 2/3


def test_zero_denominators_give_zero():
    c = confusion([False], [False])
    assert c.precision == 0.0 and c.recall == 0.0 and c.f1 == 0.0


def test_error_rows_count_as_wrong():
    rows = [row(expected="rejeitada", violated="no_text", approved=None, rules=None, error="bad json"),
            row(expected="aprovada", approved=None, rules=None, error="bad json")]
    m = compute_metrics(rows)
    assert m["overall"].accuracy == 0.0 and m["errors"] == 2


def test_per_rule_and_right_reason():
    ok = {r: True for r in RULES}
    rows = [row(expected="rejeitada", violated="no_text", approved=False, rules={**ok, "real_photo": False}),
            row(expected="rejeitada", violated="no_text", approved=False, rules={**ok, "no_text": False}),
            row(expected="aprovada", approved=True, rules=ok)]
    m = compute_metrics(rows)
    assert m["overall"].accuracy == 1.0
    assert m["right_reason_rate"] == 0.5
    assert m["by_rule"]["no_text"].tp == 1 and m["by_rule"]["no_text"].fn == 1
    assert m["by_rule"]["real_photo"].fp == 1


def test_accuracy_ci_wilson():
    c = confusion([True] * 200, [True] * 179 + [False] * 21)  # 89.5% of 200, the final run
    lo, hi = c.accuracy_ci
    assert round(lo, 3) == 0.845 and round(hi, 3) == 0.930
    assert confusion([], []).accuracy_ci == (0.0, 0.0)
