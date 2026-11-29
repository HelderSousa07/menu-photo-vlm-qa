import io
import random

import pytest
from PIL import Image, ImageDraw

from menuqa.dataset.defects import DEFECTS, add_text, cartoonize, crop_off_center


def _photo() -> Image.Image:
    img = Image.new("RGB", (512, 384), (200, 180, 150))
    d = ImageDraw.Draw(img)
    d.ellipse((96, 64, 416, 320), fill=(240, 240, 235))
    d.ellipse((176, 128, 336, 256), fill=(180, 60, 40))
    return img


def _bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_defects_keys():
    assert set(DEFECTS) == {"no_text", "whole_centered", "real_photo"}


@pytest.mark.parametrize("fn", [add_text, crop_off_center, cartoonize])
def test_returns_different_rgb_image(fn):
    src = _photo()
    out = fn(src, random.Random(1))
    assert out.mode == "RGB"
    assert _bytes(out) != _bytes(src)


@pytest.mark.parametrize("fn", [add_text, crop_off_center, cartoonize])
def test_same_seed_same_bytes(fn):
    assert _bytes(fn(_photo(), random.Random(7))) == _bytes(fn(_photo(), random.Random(7)))


def test_crop_reduces_area():
    src = _photo()
    for seed in range(20):
        out = crop_off_center(src, random.Random(seed))
        assert out.width * out.height <= 0.6 * src.width * src.height
