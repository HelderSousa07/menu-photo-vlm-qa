import argparse
import csv
import json
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import httpx

from menuqa.harness.batches import chunk, make_zip
from menuqa.harness.history import compare_runs, is_correct, previous_run
from menuqa.harness.metrics import GATE_ACCURACY, GATE_RECALL, Confusion, compute_metrics, passes_gate
from menuqa.harness.report import render_live, render_report
from menuqa.rules import CATEGORIES

VALIDATE_TIMEOUT = 600.0
WARMUP_TIMEOUT = 300.0
GATE = GATE_ACCURACY


def gate_exit_code(c: Confusion) -> int:
    return 0 if passes_gate(c) else 1


def execute(rows: list[dict], data_dir: Path, run_dir: Path, http: httpx.Client, meta: dict | None = None) -> list[dict]:
    """Validate rows in batches of 20, saving each raw response; saved batches are skipped.

    live.html is refreshed before each batch goes to the model, so a browser can follow the run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    out = []
    batches = chunk(rows)
    for i, batch in enumerate(batches):
        path = run_dir / f"batch_{i:03d}.json"
        t0 = time.monotonic()
        cached = path.exists()
        if cached:
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            render_live(run_dir, rows, out, batch, data_dir, meta or {})
            resp = http.post(
                "/validate",
                files={"batch": ("batch.zip", make_zip(batch, data_dir), "application/zip")},
                timeout=VALIDATE_TIMEOUT,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"batch {i}: service answered {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        by_file = {r["file"]: r for r in data["results"]}
        for row in batch:
            res = by_file.get(row["file"])
            if res is None:
                raise RuntimeError(f"batch {i}: no result for {row['file']}")
            out.append({**row, "approved": res["approved"], "rules": res["rules"],
                        "reasons": res.get("reasons"), "time_ms": res.get("time_ms"),
                        "error": res.get("error"),
                        "validator_version": data.get("validator_version")})
        hits = sum(map(is_correct, out))
        took = "saved earlier" if cached else f"{time.monotonic() - t0:5.1f} s"
        print(f"batch {i + 1:>2}/{len(batches)}  images {len(out):>3}/{len(rows)}  "
              f"correct so far {hits}/{len(out)} ({hits / len(out):.1%})  {took}", flush=True)
    return out


def summary(m: dict, seconds_per_image) -> str:
    """Terminal summary: image-level confusion matrix, metrics, per-rule recall and the gate verdict."""
    c = m["overall"]
    rules = "  ".join(f"{k} {v.recall:.0%}" for k, v in m["by_rule"].items())
    passed = passes_gate(c)
    return "\n".join([
        "",
        "                  predicted rejected   predicted approved",
        f"expected rejected   {c.tp:>4} (TP)            {c.fn:>4} (FN)",
        f"expected approved   {c.fp:>4} (FP)            {c.tn:>4} (TN)",
        "",
        f"accuracy {c.accuracy:.1%} (95% CI {c.accuracy_ci[0]:.1%}-{c.accuracy_ci[1]:.1%})  precision {c.precision:.1%}  recall {c.recall:.1%}  "
        f"F1 {c.f1:.1%}  right reason {m['right_reason_rate']:.1%}  errors {m['errors']}  "
        f"{seconds_per_image} s/image",
        f"recall per rule: {rules}",
        f"gate accuracy {GATE_ACCURACY:.0%} + recall {GATE_RECALL:.0%}: {'PASSED' if passed else 'FAILED'} (exit {0 if passed else 1})",
    ])


def load_rows(split: str, category: str | None) -> list[dict]:
    with open(Path("labels") / f"{split}.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if category is None or r["category"] == category]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="menuqa.harness.run")
    ap.add_argument("--split", choices=["test", "tune"], default="test")
    ap.add_argument("--category", choices=list(CATEGORIES))
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--open", action="store_true", help="open the live page in the browser")
    a = ap.parse_args(argv)

    run_dir = a.resume or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    meta_path = run_dir / "meta.json"
    if a.resume:
        if not meta_path.exists():
            print(f"error: {meta_path} not found", file=sys.stderr)
            return 1
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta["split"], meta["category"]) != (a.split, a.category):
            print(f"error: run was split={meta['split']} category={meta['category']}; "
                  "pass matching --split/--category", file=sys.stderr)
            return 1
    else:
        run_dir.mkdir(parents=True)
        meta = {"split": a.split, "category": a.category}
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    rows = load_rows(a.split, a.category)
    data_dir = Path("data") / a.split
    live = render_live(run_dir, rows, [], [], data_dir, meta)
    print(f"live: {live}", flush=True)
    if a.open:
        webbrowser.open(live.resolve().as_uri())
    start = None
    try:
        with httpx.Client(base_url=a.url) as http:
            if not all((run_dir / f"batch_{i:03d}.json").exists() for i in range(len(chunk(rows)))):
                http.post("/warmup", timeout=WARMUP_TIMEOUT).raise_for_status()
            start = time.monotonic()  # warmup is not timed
            results = execute(rows, data_dir, run_dir, http, meta)
    except (httpx.HTTPError, RuntimeError, ValueError) as e:
        if start is not None:  # keep the failed invocation's time so resumes report the total
            meta["duration_s"] = round(meta.get("duration_s", 0) + time.monotonic() - start, 1)
            meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"run stopped: {e}\nresume with: --resume {run_dir.as_posix()}", file=sys.stderr)
        return 1

    versions = {r["validator_version"] for r in results}
    if len(versions) > 1:
        print(f"error: batches come from different validator versions: {sorted(map(str, versions))}; "
              "start a new run instead of resuming", file=sys.stderr)
        return 1

    m = compute_metrics(results)
    timed = [r["time_ms"] for r in results if r["time_ms"] is not None]
    meta.update(
        validator_version=results[0]["validator_version"] if results else None,
        duration_s=round(meta.get("duration_s", 0) + (time.monotonic() - start if start else 0), 1),  # resumes accumulate
        seconds_per_image=round(sum(timed) / 1000 / len(timed), 3) if timed else None,
        images=len(results),
    )
    (run_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    prev = previous_run(run_dir.parent, run_dir, a.split, a.category)
    comparison = None
    if prev:
        comparison = compare_runs(results, json.loads((prev / "results.json").read_text(encoding="utf-8")))
    report = render_report(run_dir, m, results, meta, comparison, data_dir, GATE)
    render_live(run_dir, rows, results, [], data_dir, meta, finished=True, threshold=GATE)
    print(summary(m, meta["seconds_per_image"]))
    print(f"report: {report}")
    return gate_exit_code(m["overall"])


if __name__ == "__main__":
    sys.exit(main())
