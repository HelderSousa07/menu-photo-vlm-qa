import json

from menuqa.harness.history import compare_runs, previous_run
from menuqa.rules import RULES


def row(file, expected, approved, category="pizza", error=None):
    return {"file": file, "category": category, "expected": expected, "violated_rule": "",
            "approved": approved, "rules": {r: True for r in RULES}, "error": error}


def test_compare_lists_fixed_and_broken():
    prev = [row("a", "aprovada", False), row("b", "aprovada", True), row("c", "rejeitada", False)]
    cur = [row("a", "aprovada", True), row("b", "aprovada", False), row("c", "rejeitada", False)]
    d = compare_runs(cur, prev)
    assert d["fixed"] == ["a"] and d["broken"] == ["b"]
    assert d["accuracy_delta"] == 0.0
    assert d["by_category_delta"]["pizza"] == 0.0


def test_previous_run_matches_split_and_category(tmp_path):
    def mk(name, split, cat, results=True):
        d = tmp_path / name
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"split": split, "category": cat}))
        if results:
            (d / "results.json").write_text("[]")

    mk("20260101-000001", "tune", "pizza")
    mk("20260101-000002", "test", None)
    mk("20260101-000003", "tune", "pizza", results=False)
    mk("20260101-000004", "tune", "pizza")
    mk("20260101-000005", "tune", "pizza")
    assert previous_run(tmp_path, tmp_path / "20260101-000005", "tune", "pizza").name == "20260101-000004"
    assert previous_run(tmp_path, tmp_path / "20260101-000004", "tune", "pizza").name == "20260101-000001"
    assert previous_run(tmp_path, tmp_path / "20260101-000002", "test", None) is None
