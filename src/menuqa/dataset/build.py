"""Assemble the labeled test/tune sets from the human-reviewed raw photos."""
import csv
import random
from pathlib import Path

from PIL import Image

from menuqa.dataset.defects import DEFECTS
from menuqa.rules import CATEGORIES, RULES

COLUMNS = ["file", "category", "item_name", "expected", "violated_rule", "origin", "human_reviewed"]
SPLITS = {"test": (20, 4, "t"), "tune": (5, 1, "u")}  # name -> (clean, per rule, file tag)


def _row(split, cat, n, item, rule, origin):
    return {"file": f"{cat}/{cat}_{SPLITS[split][2]}_{n:03d}.jpg", "category": cat, "item_name": item,
            "expected": "rejeitada" if rule else "aprovada", "violated_rule": rule,
            "origin": origin, "human_reviewed": "true"}


def build(review_rows: list[dict], raw_dir: Path, out_dir: Path, seed: int = 42) -> tuple[list[dict], list[dict]]:
    for r in review_rows:
        if not (raw_dir / r["category"] / r["raw_file"]).is_file():
            raise FileNotFoundError(f"review lists missing raw file: {r['category']}/{r['raw_file']}")
    names, cats = list(CATEGORIES.values()), list(CATEGORIES)
    rows: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for ci, cat in enumerate(cats):
        pools = {st: sorted(r["raw_file"] for r in review_rows if r["category"] == cat and r["status"] == st)
                 for st in ("clean", "hands")}
        need_clean = sum(c + per * 4 for c, per, _ in SPLITS.values())  # originals + 3 defects + matches_name
        need_hands = sum(per for _, per, _ in SPLITS.values())
        short = {k: n - len(pools[k]) for k, n in (("clean", need_clean), ("hands", need_hands)) if len(pools[k]) < n}
        if short:
            raise ValueError(f"{cat}: not enough reviewed images, missing " + ", ".join(f"{n} {k}" for k, n in short.items()))
        # "rejected" = once clean, later thrown out by the human review. They stay in the shuffle so every
        # other image keeps its slot (old runs stay comparable); each one's slot goes to an unused clean image.
        rejected = {r["raw_file"] for r in review_rows if r["category"] == cat and r["status"] == "rejected"}
        order = sorted(set(pools["clean"]) | rejected)
        rng = random.Random(f"{seed}:{cat}")
        rng.shuffle(order)
        rng.shuffle(pools["hands"])
        spare = iter([f for f in order[need_clean:] if f not in rejected])
        pools["clean"] = [next(spare) if f in rejected else f for f in order[:need_clean]]
        clean, hands = iter(pools["clean"]), iter(pools["hands"])
        other = names[(ci + 1) % len(names)]
        for split, (n_ok, per, _) in SPLITS.items():
            jobs = [(next(clean), None, names[ci], "") for _ in range(n_ok)]
            for rule in RULES:
                for _ in range(per):
                    src = next(hands) if rule == "no_hands" else next(clean)
                    jobs.append((src, rule, other if rule == "matches_name" else names[ci], rule))
            for n, (src, rule, item, _) in enumerate(jobs):
                img = Image.open(raw_dir / cat / src).convert("RGB")
                origin = "gerada" if rule in DEFECTS else "original"
                if rule in DEFECTS:
                    img = DEFECTS[rule](img, rng)
                row = _row(split, cat, n, item, rule or "", origin)
                row["_source"] = f"{cat}/{src}"  # not a CSV column; lets callers audit raw-file reuse
                dest = out_dir / split / row["file"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                img.save(dest, quality=92)
                rows[split].append(row)
    return rows["test"], rows["tune"]


def main() -> None:
    with open("labels/review.csv", encoding="utf-8-sig", newline="") as f:
        review = list(csv.DictReader(f))
    test, tune = build(review, Path("data/raw"), Path("data"))
    for name, rows in (("test", test), ("tune", tune)):
        with open(f"labels/{name}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, COLUMNS, lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
