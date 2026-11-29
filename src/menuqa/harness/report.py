import os
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape

from menuqa.harness.history import is_correct
from menuqa.rules import CATEGORIES, RULE_TEXT

_env = Environment(loader=PackageLoader("menuqa.harness", "templates"), autoescape=select_autoescape(["j2", "html"]))
_env.filters["pct"] = lambda v: f"{v * 100:.2f}%"
_env.filters["pp"] = lambda v: f"{v * 100:+.1f} pp"


def render_report(run_dir: Path, metrics: dict, rows: list[dict], meta: dict,
                  comparison: dict | None, data_dir: Path, threshold: float = 0.94) -> Path:
    """Write run_dir/report.html; thumbnails are linked relative to it (the report is not published)."""
    def card(r):
        return {**r, "thumb": Path(os.path.relpath(data_dir / r["file"], run_dir)).as_posix(),
                "predicted": "aprovada" if r["approved"] else "rejeitada",
                "failed": [k for k, ok in (r["rules"] or {}).items() if ok is False]}

    wrong = [r for r in rows if r.get("error") is None and not is_correct(r)]
    category = meta.get("category")
    html = _env.get_template("report.html.j2").render(
        m=metrics, meta=meta, cmp=comparison, threshold=threshold,
        passed=metrics["overall"].accuracy >= threshold,
        false_pos=[card(r) for r in wrong if r["expected"] == "aprovada"],
        false_neg=[card(r) for r in wrong if r["expected"] == "rejeitada"],
        errors=[card(r) for r in rows if r.get("error") is not None],
        rule_text=RULE_TEXT, categories=CATEGORIES, partial=category,
    )
    out = run_dir / "report.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    return out
