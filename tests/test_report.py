from menuqa.harness.metrics import Confusion, compute_metrics
from menuqa.harness.report import render_report
from menuqa.harness.run import GATE, gate_exit_code
from menuqa.rules import RULES

OK = {r: True for r in RULES}


def row(file, expected, approved, violated="", rules=None, reasons=None, error=None):
    return {"file": file, "category": "pizza", "item_name": "Pizza", "expected": expected,
            "violated_rule": violated, "approved": approved, "rules": rules or dict(OK),
            "reasons": reasons or {}, "time_ms": 1000, "error": error}


ROWS = [
    row("pizza/hit.jpg", "aprovada", True),
    row("pizza/fp.jpg", "aprovada", False, rules={**OK, "no_text": False}, reasons={"no_text": "RAZAO-FP"}),
    row("pizza/fn.jpg", "rejeitada", True, violated="no_hands"),
    row("pizza/err.jpg", "aprovada", True, error="timeout"),
]
META = {"split": "tune", "category": "pizza", "validator_version": "v1", "duration_s": 4,
        "seconds_per_image": 1.0, "images": 4}


def render(tmp_path, rows=ROWS, meta=META, comparison=None):
    m = compute_metrics(rows)
    out = render_report(tmp_path, m, rows, meta, comparison, tmp_path / "data")
    return out.read_text(encoding="utf-8")


def test_report_has_matrices_and_misclassified_only(tmp_path):
    html = render(tmp_path)
    assert "Versão Reprovada" in html and "Versão Aprovada" not in html
    assert "25.00%" in html  # only 1 of 4 is a hit
    for rule in RULES:
        assert f"<code>{rule}</code>" in html
    assert "RAZAO-FP" in html and "Execução parcial: apenas pizza" in html
    assert "hit.jpg" not in html
    for f in ("fp.jpg", "fn.jpg", "err.jpg"):
        assert f"data/pizza/{f}" in html
    assert html.count("<img") == 3


def test_report_passes_and_shows_comparison(tmp_path):
    rows = [row("pizza/a.jpg", "aprovada", True)]
    cmp = {"accuracy_delta": 0.05, "by_category_delta": {}, "by_rule_delta": {},
           "fixed": ["pizza/a.jpg"], "broken": []}
    html = render(tmp_path, rows, {**META, "category": None}, cmp)
    assert "Versão Aprovada" in html and "+5.0 pp" in html and "pizza/a.jpg" in html
    assert "Execução parcial" not in html


def test_gate_exit_codes():
    assert GATE == 0.94
    assert gate_exit_code(Confusion(tp=90, fn=10, tn=100)) == 0         # 95% accuracy, 90% recall
    assert gate_exit_code(Confusion(tp=89, fn=11, tn=100)) == 1         # 94.5% accuracy, 89% recall
    assert gate_exit_code(Confusion(tp=99, fn=1, tn=0, fp=7)) == 1      # 99% recall, 92.5% accuracy
    assert gate_exit_code(Confusion(tn=10)) == 0                        # no bad photos: nothing to miss


def test_verdict_does_not_round_up_to_the_threshold(tmp_path):
    m = {"overall": Confusion(tn=9399, fp=601), "by_category": {}, "by_rule": {},
         "right_reason_rate": 0.0, "errors": 0}
    html = render_report(tmp_path, m, [], META, None, tmp_path / "data").read_text(encoding="utf-8")
    assert "Versão Reprovada" in html and "93.99%" in html and "94.00%" in html


def test_model_reasons_are_escaped(tmp_path):
    rows = [row("pizza/x.jpg", "aprovada", False, rules={**OK, "no_text": False},
                reasons={"no_text": "<script>alert(1)</script>"})]
    html = render(tmp_path, rows)
    assert "<script>alert(1)" not in html and "&lt;script&gt;alert(1)" in html


def test_live_page_shows_progress_and_states(tmp_path):
    from menuqa.harness.report import render_live
    rows = [dict(r, category="pizza") for r in ROWS] + [row("pizza/next.jpg", "aprovada", True), row("pizza/later.jpg", "aprovada", True)]
    html = render_live(tmp_path, rows, ROWS, [rows[4]], tmp_path / "data", {"split": "test"}).read_text(encoding="utf-8")
    assert 'http-equiv="refresh"' in html and "4 de 6 imagens" in html
    for state in ("hit", "fp", "fn", "err", "running", "pending"):
        assert f'class="cell {state}"' in html
    assert "RAZAO-FP" in html
    done = render_live(tmp_path, rows, ROWS, [], tmp_path / "data", {"split": "test"}, finished=True).read_text(encoding="utf-8")
    assert 'http-equiv="refresh"' not in done and 'href="report.html"' in done
