"""Contact sheets (5x6 numbered thumbnails) for the human review of raw photos."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLS, ROWS, THUMB = 5, 6, 220


def make_sheets(raw_dir: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
    except OSError:
        font = ImageFont.load_default(size=22)
    written = []
    for cat_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        files = sorted(cat_dir.glob("*.jpg"))
        for k, start in enumerate(range(0, len(files), COLS * ROWS)):
            sheet = Image.new("RGB", (COLS * THUMB, ROWS * THUMB), "white")
            draw = ImageDraw.Draw(sheet)
            for j, f in enumerate(files[start:start + COLS * ROWS]):
                x, y = (j % COLS) * THUMB, (j // COLS) * THUMB
                with Image.open(f) as im:
                    sheet.paste(im.convert("RGB").resize((THUMB - 2, THUMB - 2)), (x + 1, y + 1))
                box = draw.textbbox((x + 4, y + 4), f.stem, font=font)
                draw.rectangle((box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3), fill="black")
                draw.text((x + 4, y + 4), f.stem, font=font, fill="white")
            path = out_dir / f"{cat_dir.name}_{k}.jpg"
            sheet.save(path, quality=88)
            written.append(path)
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/sheets"))
    a = ap.parse_args()
    for p in make_sheets(a.raw_dir, a.out_dir):
        print(p)
