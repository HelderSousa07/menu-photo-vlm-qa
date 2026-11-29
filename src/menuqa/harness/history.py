import json
from pathlib import Path

from menuqa.harness.metrics import compute_metrics


def previous_run(runs_dir: Path, current: Path, split: str, category: str | None) -> Path | None:
    """Most recent finished run before `current` with the same split and category."""
    for d in sorted(runs_dir.iterdir(), reverse=True):
        if d.name >= current.name or not (d / "results.json").exists() or not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if (meta.get("split"), meta.get("category")) == (split, category):
            return d
    return None


def is_correct(row: dict) -> bool:
    """Image-level hit: predicted verdict equals the expected one (an error is never a hit)."""
    return row.get("error") is None and row["approved"] == (row["expected"] == "aprovada")


def compare_runs(cur_rows: list[dict], prev_rows: list[dict]) -> dict:
    cur, prev = compute_metrics(cur_rows), compute_metrics(prev_rows)
    was = {r["file"]: is_correct(r) for r in prev_rows}
    now = {r["file"]: is_correct(r) for r in cur_rows}
    shared = [f for f in now if f in was]
    return {
        "accuracy_delta": cur["overall"].accuracy - prev["overall"].accuracy,
        "by_category_delta": {k: c.accuracy - prev["by_category"][k].accuracy
                              for k, c in cur["by_category"].items() if k in prev["by_category"]},
        "by_rule_delta": {k: c.accuracy - prev["by_rule"][k].accuracy for k, c in cur["by_rule"].items()},
        "fixed": [f for f in shared if now[f] and not was[f]],
        "broken": [f for f in shared if was[f] and not now[f]],
    }
