import csv
import io
import json
import zipfile

import httpx
import pytest

from menuqa.harness.run import execute
from menuqa.rules import RULES


def make_rows(tmp_path, n=45):
    rows = []
    for i in range(n):
        (tmp_path / f"f{i}.jpg").write_bytes(b"x")
        rows.append({"file": f"f{i}.jpg", "category": "c", "item_name": "Pizza",
                     "expected": "aprovada", "violated_rule": ""})
    return rows


def _zip_of(req):
    body = req.read()
    return body[body.index(b"PK\x03\x04"):body.rindex(b"PK\x05\x06") + 22]


def client(calls, fail_on=None):
    def handler(req):
        calls.append(1)
        if fail_on == len(calls):
            return httpx.Response(503, json={"detail": "down"})
        z = zipfile.ZipFile(io.BytesIO(_zip_of(req)))
        files = [r["file"] for r in csv.DictReader(io.StringIO(z.read("manifest.csv").decode("utf-8")))]
        return httpx.Response(200, json={"validator_version": "v", "results": [
            {"file": f, "approved": True, "rules": {}, "reasons": [], "time_ms": 10, "error": None}
            for f in files]})
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://t")


def test_execute_saves_each_batch_and_joins_labels(tmp_path):
    rows = make_rows(tmp_path)
    run = tmp_path / "run"
    out = execute(rows, tmp_path, run, client([]))
    assert [r["file"] for r in out] == [r["file"] for r in rows]
    assert out[0]["approved"] is True and out[0]["expected"] == "aprovada"
    assert sorted(p.name for p in run.glob("batch_*.json")) == [
        "batch_000.json", "batch_001.json", "batch_002.json"]


def test_resume_skips_saved_batches(tmp_path):
    rows = make_rows(tmp_path)
    run = tmp_path / "run"
    execute(rows[:20], tmp_path, run, client([]))
    calls = []
    out = execute(rows, tmp_path, run, client(calls))
    assert len(calls) == 2 and len(out) == 45


def test_503_stops_and_keeps_saved_batches(tmp_path):
    rows = make_rows(tmp_path)
    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="503"):
        execute(rows, tmp_path, run, client([], fail_on=2))
    assert (run / "batch_000.json").exists() and not (run / "batch_001.json").exists()
    assert json.loads((run / "batch_000.json").read_text())["validator_version"] == "v"


def test_resume_accumulates_duration(tmp_path, monkeypatch):
    from menuqa.harness.run import main
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "tune.csv").write_text(
        "file,category,item_name,expected,violated_rule,origin,human_reviewed\n"
        "pizza/a.jpg,pizza,Pizza,aprovada,,original,true\n", encoding="utf-8")
    run = tmp_path / "runs" / "20260101-000001"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"split": "tune", "category": None, "duration_s": 68.0}))
    ok = {r: True for r in RULES}
    (run / "batch_000.json").write_text(json.dumps({"validator_version": "v", "results": [
        {"file": "pizza/a.jpg", "approved": True, "rules": ok, "reasons": {}, "time_ms": 1, "error": None}]}))
    monkeypatch.chdir(tmp_path)
    main(["--split", "tune", "--resume", str(run)])
    assert json.loads((run / "meta.json").read_text())["duration_s"] >= 68.0


def _resume_setup(tmp_path, monkeypatch, versions):
    (tmp_path / "labels").mkdir()
    rows = "".join(f"pizza/{i}.jpg,pizza,Pizza,aprovada,,original,true\n" for i in range(len(versions) * 20))
    (tmp_path / "labels" / "tune.csv").write_text(
        "file,category,item_name,expected,violated_rule,origin,human_reviewed\n" + rows, encoding="utf-8")
    run = tmp_path / "runs" / "20260101-000001"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"split": "tune", "category": None}))
    ok = {r: True for r in RULES}
    for b, v in enumerate(versions):
        (run / f"batch_{b:03d}.json").write_text(json.dumps({"validator_version": v, "results": [
            {"file": f"pizza/{i}.jpg", "approved": True, "rules": ok, "reasons": {}, "time_ms": 1, "error": None}
            for i in range(b * 20, b * 20 + 20)]}))
    monkeypatch.chdir(tmp_path)
    return run


def test_resume_rejects_mixed_validator_versions(tmp_path, monkeypatch, capsys):
    from menuqa.harness.run import main
    run = _resume_setup(tmp_path, monkeypatch, ["a", "b"])
    assert main(["--split", "tune", "--resume", str(run)]) == 1
    assert "different validator versions" in capsys.readouterr().err
    assert not (run / "results.json").exists()


def test_failure_records_elapsed_and_handles_bad_json(tmp_path, monkeypatch, capsys):
    from menuqa.harness import run as runmod
    run = _resume_setup(tmp_path, monkeypatch, ["a"])
    (run / "batch_000.json").unlink()
    (tmp_path / "data" / "tune" / "pizza").mkdir(parents=True)
    for i in range(20):
        (tmp_path / "data" / "tune" / "pizza" / f"{i}.jpg").write_bytes(b"x")
    handler = lambda req: httpx.Response(200, content=b"not json") if req.url.path == "/validate" \
        else httpx.Response(200)
    real = httpx.Client
    monkeypatch.setattr(runmod.httpx, "Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    assert runmod.main(["--split", "tune", "--resume", str(run)]) == 1
    assert "resume with" in capsys.readouterr().err
    assert "duration_s" in json.loads((run / "meta.json").read_text())


def test_unknown_category_rejected():
    from menuqa.harness.run import main
    with pytest.raises(SystemExit):
        main(["--category", "nope"])


def test_summary_shows_matrix_and_gate():
    from menuqa.harness.metrics import Confusion
    from menuqa.harness.run import summary
    m = {"overall": Confusion(tp=80, tn=99, fp=1, fn=20), "by_rule": {"no_text": Confusion(tp=4)},
         "right_reason_rate": 1.0, "errors": 0}
    out = summary(m, 2.2)
    assert "80 (TP)" in out and "20 (FN)" in out and "accuracy 89.5%" in out
    assert "gate accuracy 94% + recall 90%: FAILED (exit 1)" in out and "no_text 100%" in out
