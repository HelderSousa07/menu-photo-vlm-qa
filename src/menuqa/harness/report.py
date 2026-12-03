import os
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape

from menuqa.harness.history import is_correct
from menuqa.harness.metrics import GATE_RECALL, Confusion, passes_gate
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
        m=metrics, meta=meta, cmp=comparison, threshold=threshold, recall_gate=GATE_RECALL,
        passed=passes_gate(metrics["overall"], threshold),
        false_pos=[card(r) for r in wrong if r["expected"] == "aprovada"],
        false_neg=[card(r) for r in wrong if r["expected"] == "rejeitada"],
        errors=[card(r) for r in rows if r.get("error") is not None],
        rule_text=RULE_TEXT, categories=CATEGORIES, partial=category,
    )
    out = run_dir / "report.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    return out


def render_live(run_dir: Path, rows: list[dict], done: list[dict], running: list[dict], data_dir: Path,
                meta: dict, finished: bool = False, threshold: float = 0.94) -> Path:
    """Write run_dir/live.html: a self-refreshing page that shows the regression as batches come back."""
    by_file = {r["file"]: r for r in done}
    now = {r["file"] for r in running}
    groups: dict[str, list[dict]] = {}
    for row in rows:
        r = by_file.get(row["file"])
        cell = {"file": row["file"], "thumb": Path(os.path.relpath(data_dir / row["file"], run_dir)).as_posix(),
                "label": "", "title": f"{row['file']} · item: {row['item_name']} · esperado: {row['expected']}"}
        if r is None:
            cell["state"] = "running" if row["file"] in now else "pending"
        elif r.get("error") is not None:
            cell.update(state="err", label="erro", title=cell["title"] + f" · erro: {r['error']}")
        else:
            failed = [k for k, ok in (r["rules"] or {}).items() if ok is False]
            cell["state"] = "hit" if is_correct(r) else ("fn" if r["approved"] else "fp")
            cell["label"] = {"fn": "FN", "fp": "FP"}.get(cell["state"], "")
            cell["title"] += f" · previsto: {'aprovada' if r['approved'] else 'rejeitada'}"
            cell["title"] += "".join(f" · {k}: {(r.get('reasons') or {}).get(k, 'reprovada')}" for k in failed)
        groups.setdefault(row["category"], []).append(cell)

    m, errors = Confusion(), 0  # overall only: the live page must not depend on the per-rule data
    for r in done:
        true, failed = r["expected"] == "rejeitada", r.get("error") is not None
        errors += failed
        m.add(true, (not true) if failed else not r["approved"])  # an error always counts as wrong
    timed = [r["time_ms"] for r in done if r.get("time_ms") is not None]
    spi = sum(timed) / 1000 / len(timed) if timed else None
    left = len(rows) - len(done)
    eta = f"{round(left * spi / 60)} min" if spi and left else None
    html = _env.get_template("live.html.j2").render(
        m=m, errors=errors, hits=sum(map(is_correct, done)),
        done=len(done), total=len(rows), batch=min(len(done) // 20 + 1, -(-len(rows) // 20)),
        batches=-(-len(rows) // 20), groups=groups.items(), categories=CATEGORIES, threshold=threshold,
        recall_gate=GATE_RECALL, passed=bool(done) and passes_gate(m, threshold), finished=finished, sec_per_image=spi, eta=eta,
        split=meta.get("split"), category=meta.get("category"),
        version=done[0].get("validator_version") if done else None,
    )
    out = run_dir / "live.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    return out
