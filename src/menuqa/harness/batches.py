import csv
import io
import zipfile
from pathlib import Path


def chunk(items: list, size: int = 20) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def make_zip(rows: list[dict], data_dir: Path) -> bytes:
    """Zip of the images plus a UTF-8 manifest.csv (file,item_name)."""
    buf = io.BytesIO()
    manifest = io.StringIO(newline="")
    w = csv.writer(manifest, lineterminator="\n")
    w.writerow(["file", "item_name"])
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for r in rows:
            z.write(Path(data_dir) / r["file"], r["file"])
            w.writerow([r["file"], r["item_name"]])
        z.writestr("manifest.csv", manifest.getvalue().encode("utf-8"))
    return buf.getvalue()
