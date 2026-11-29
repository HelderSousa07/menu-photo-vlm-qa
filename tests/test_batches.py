import csv
import io
import zipfile

from menuqa.harness.batches import chunk, make_zip


def test_chunk_45_gives_20_20_5():
    assert [len(c) for c in chunk(list(range(45)))] == [20, 20, 5]


def test_zip_has_images_and_utf8_manifest(tmp_path):
    (tmp_path / "burger").mkdir()
    (tmp_path / "burger" / "a.jpg").write_bytes(b"img")
    rows = [{"file": "burger/a.jpg", "item_name": "Hambúrguer"}]
    z = zipfile.ZipFile(io.BytesIO(make_zip(rows, tmp_path)))
    assert z.read("burger/a.jpg") == b"img"
    got = list(csv.DictReader(io.StringIO(z.read("manifest.csv").decode("utf-8"))))
    assert got == [{"file": "burger/a.jpg", "item_name": "Hambúrguer"}]
