"""Download Food-101 train images per category from the Hugging Face datasets-server."""
import argparse
import io
import time
from pathlib import Path

import httpx
from PIL import Image

from menuqa.rules import CATEGORIES

URL = "https://datasets-server.huggingface.co/filter"
PAGE = 100


def _get(client: httpx.Client, url: str, **kw) -> httpx.Response:
    for attempt in (0, 1):
        try:
            r = client.get(url, timeout=60, **kw)
            r.raise_for_status()
            time.sleep(0.3)
            return r
        except httpx.HTTPError:
            if attempt:
                raise
            time.sleep(3)


def fetch_category(client: httpx.Client, cat: str, count: int, raw_dir: Path) -> int:
    out = raw_dir / cat
    out.mkdir(parents=True, exist_ok=True)
    got = 0
    for offset in range(0, count, PAGE):
        params = {"dataset": "ethz/food101", "config": "default", "split": "train",
                  "where": "", "offset": offset, "length": min(PAGE, count - offset)}
        data = _get(client, URL, params={**params, "where": f'"label"={_label_id(client, cat)}'}).json()
        for i, row in enumerate(data["rows"], start=offset):
            dest = out / f"{i:03d}.jpg"
            if not dest.exists():
                img = Image.open(io.BytesIO(_get(client, row["row"]["image"]["src"]).content))
                img.convert("RGB").save(dest, quality=92)
            got += 1
    return got


_ids: dict[str, int] = {}


def _label_id(client: httpx.Client, cat: str) -> int:
    if not _ids:
        r = _get(client, URL, params={"dataset": "ethz/food101", "config": "default", "split": "train",
                                      "where": '"label"=0', "offset": 0, "length": 1}).json()
        names = next(f["type"]["names"] for f in r["features"] if f["name"] == "label")
        _ids.update({n: i for i, n in enumerate(names)})
    return _ids[cat]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=150)
    ap.add_argument("--category", choices=list(CATEGORIES))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    a = ap.parse_args()
    with httpx.Client(follow_redirects=True) as client:
        for cat in [a.category] if a.category else CATEGORIES:
            print(cat, fetch_category(client, cat, a.per_category, a.raw_dir), flush=True)


if __name__ == "__main__":
    main()
