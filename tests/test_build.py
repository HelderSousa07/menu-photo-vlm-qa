from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from menuqa.dataset.build import build
from menuqa.rules import CATEGORIES, RULES

CLEAN, HANDS = 50, 5


def make_raw(tmp_path: Path, clean: int = CLEAN, hands: int = HANDS):
    raw, review = tmp_path / "raw", []
    for ci, cat in enumerate(CATEGORIES):
        (raw / cat).mkdir(parents=True)
        for i in range(clean + hands):
            Image.new("RGB", (64, 48), (ci * 40, i * 4 % 256, 99)).save(raw / cat / f"{i:03d}.jpg")
            review.append({"category": cat, "raw_file": f"{i:03d}.jpg",
                           "status": "clean" if i < clean else "hands"})
    return raw, review


def test_counts_per_split_and_rule(tmp_path):
    raw, review = make_raw(tmp_path)
    test, tune = build(review, raw, tmp_path / "out")
    for rows, per_rule, ok in ((test, 4, 20), (tune, 1, 5)):
        for cat in CATEGORIES:
            c = [r for r in rows if r["category"] == cat]
            assert len(c) == ok + per_rule * len(RULES)
            assert sum(r["expected"] == "aprovada" for r in c) == ok
            assert Counter(r["violated_rule"] for r in c if r["violated_rule"]) == {r: per_rule for r in RULES}
            assert all(r["human_reviewed"] == "true" for r in c)
    assert all((tmp_path / "out" / "test" / r["file"]).exists() for r in test)
    assert all((tmp_path / "out" / "tune" / r["file"]).exists() for r in tune)


def test_no_raw_file_reused(tmp_path):
    raw, review = make_raw(tmp_path, clean=45)
    test, tune = build(review, raw, tmp_path / "out")
    sources = [r["_source"] for r in test + tune]
    assert len(sources) == len(set(sources))


def test_sources_match_status(tmp_path):
    raw, review = make_raw(tmp_path)
    status = {f"{r['category']}/{r['raw_file']}": r["status"] for r in review}
    test, tune = build(review, raw, tmp_path / "out")
    for r in test + tune:
        want = "hands" if r["violated_rule"] == "no_hands" else "clean"
        assert status[r["_source"]] == want, r


def test_missing_raw_file_fails_before_writing(tmp_path):
    raw, review = make_raw(tmp_path)
    (raw / "sushi" / "007.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="sushi/007.jpg"):
        build(review, raw, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_main_reads_bom_review_and_writes_exact_columns(tmp_path, monkeypatch):
    import csv

    from menuqa.dataset import build as mod
    raw, review = make_raw(tmp_path)
    (tmp_path / "labels").mkdir()
    with open(tmp_path / "labels/review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ["category", "raw_file", "status"])
        w.writeheader()
        w.writerows(review)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/raw").rmdir() if (tmp_path / "data/raw").exists() else None
    raw.rename(tmp_path / "data/raw")
    mod.main()
    with open(tmp_path / "labels/test.csv", encoding="utf-8", newline="") as f:
        assert next(csv.reader(f)) == mod.COLUMNS
    assert (tmp_path / "labels/tune.csv").exists()


def test_matches_name_uses_other_category_name(tmp_path):
    raw, review = make_raw(tmp_path)
    test, _ = build(review, raw, tmp_path / "out")
    names, cats = list(CATEGORIES.values()), list(CATEGORIES)
    for r in test:
        if r["violated_rule"] == "matches_name":
            assert r["item_name"] == names[(cats.index(r["category"]) + 1) % len(cats)]
        else:
            assert r["item_name"] == CATEGORIES[r["category"]]


def test_deterministic_with_seed(tmp_path):
    raw, review = make_raw(tmp_path)
    a = build(review, raw, tmp_path / "a")
    b = build(review, raw, tmp_path / "b")
    assert a == b
    assert (tmp_path / "a/test" / a[0][0]["file"]).read_bytes() == (tmp_path / "b/test" / b[0][0]["file"]).read_bytes()


def test_not_enough_images_raises_with_category(tmp_path):
    raw, review = make_raw(tmp_path, clean=40)
    with pytest.raises(ValueError, match=r"pizza.*5"):
        build(review, raw, tmp_path / "out")


def test_rejected_image_replaced_without_moving_others(tmp_path):
    raw, review = make_raw(tmp_path)
    before, _ = build(review, raw, tmp_path / "a")
    gone = before[0]["_source"].split("/")[1]
    for r in review:
        if r["category"] == before[0]["category"] and r["raw_file"] == gone:
            r["status"] = "rejected"
    after, _ = build(review, raw, tmp_path / "b")
    assert after[0]["_source"] != before[0]["_source"]
    assert [a["_source"] for a in after[1:]] == [b["_source"] for b in before[1:]]
    assert gone not in {r["_source"].split("/")[1] for r in after if r["category"] == before[0]["category"]}
