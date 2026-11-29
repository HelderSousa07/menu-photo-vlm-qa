"""Pure image defect generators: each breaks exactly one menu-photo rule."""
import random
from collections.abc import Callable

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

_TEXTS = ["PROMO -30%", "@restaurante", "R$ 29,90", "OFERTA", "www.menu.com", "COMBO R$ 19,90"]
_FONTS = ["C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"]


def _font(size: int) -> ImageFont.ImageFont:
    for path in _FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def add_text(img: Image.Image, rng: random.Random) -> Image.Image:
    base = img.convert("RGBA")
    font = _font(max(12, int(base.height * rng.uniform(0.08, 0.12))))
    text = rng.choice(_TEXTS)
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    x = rng.randint(0, max(0, base.width - (r - l))) - l
    y = rng.randint(0, max(0, base.height - (b - t))) - t
    color = rng.choice([(255, 255, 255), (255, 235, 0), (230, 30, 30), (0, 0, 0)])
    draw.text((x, y), text, font=font, fill=color + (210,), stroke_width=2,
              stroke_fill=(0, 0, 0, 160) if color != (0, 0, 0) else (255, 255, 255, 160))
    return Image.alpha_composite(base, layer).convert("RGB")


def crop_off_center(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.convert("RGB")
    scale = rng.uniform(0.45, 0.6) ** 0.5  # per-axis, so kept area is 45-60%
    w, h = int(img.width * scale), int(img.height * scale)
    x = 0 if rng.random() < 0.5 else img.width - w
    y = 0 if rng.random() < 0.5 else img.height - h
    return img.crop((x, y, x + w, y + h))


def cartoonize(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.convert("RGB")
    smooth = img.filter(ImageFilter.MedianFilter(7)).filter(ImageFilter.MedianFilter(7))
    flat = ImageOps.posterize(smooth.quantize(rng.choice([6, 8, 10]), dither=Image.Dither.NONE).convert("RGB"), 3)
    # edges from the smoothed image so photo texture/noise doesn't turn into speckle
    edges = smooth.convert("L").filter(ImageFilter.GaussianBlur(1.5)).filter(ImageFilter.FIND_EDGES)
    edges = edges.point(lambda v: 255 if v > 12 else 0)
    return Image.composite(Image.new("RGB", img.size, (20, 20, 20)), flat, edges)


DEFECTS: dict[str, Callable[[Image.Image, random.Random], Image.Image]] = {
    "no_text": add_text,
    "whole_centered": crop_off_center,
    "real_photo": cartoonize,
}
