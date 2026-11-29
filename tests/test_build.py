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
    # exactly 45 clean + 5 hands per category are needed, so any reuse would raise
    raw, review = make_raw(tmp_path, clean=45)
    test, tune = build(review, raw, tmp_path / "out")
    files = [r["file"] for r in test + tune]
    assert len(files) == len(set(files))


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
