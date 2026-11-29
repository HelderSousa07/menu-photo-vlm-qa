import io
import zipfile

from fastapi.testclient import TestClient

from menuqa.rules import RULES
from menuqa.service import create_app
from menuqa.vlm import VLMUnavailable


class FakeClient:
    version = "fake-1"

    def __init__(self, exc=None):
        self.exc, self.names = exc, []

    def check(self, image, item_name):
        if self.exc:
            raise self.exc
        self.names.append(item_name)
        return {r: True for r in RULES}

    def explain(self, image, item_name, failed):
        return {}

    def warmup(self):
        if self.exc:
            raise self.exc


def png() -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(b, "PNG")
    return b.getvalue()


def make_zip(files: dict[str, bytes], rows: list[tuple[str, str]] | None, bom=False) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, d in files.items():
            z.writestr(n, d)
        if rows is not None:
            text = "file,item_name\n" + "".join(f"{f},{i}\n" for f, i in rows)
            z.writestr("manifest.csv", text.encode("utf-8-sig" if bom else "utf-8"))
    return b.getvalue()


def post(client, data: bytes):
    return client.post("/validate", files={"batch": ("b.zip", data, "application/zip")})


def setup(exc=None):
    fake = FakeClient(exc)
    return fake, TestClient(create_app(fake))


def test_validates_batch_in_manifest_order():
    fake, tc = setup()
    rows = [("c.png", "C"), ("a.png", "A"), ("b.png", "B")]
    r = post(tc, make_zip({n: png() for n, _ in rows}, rows))
    assert r.status_code == 200
    body = r.json()
    assert body["validator_version"] == "fake-1"
    assert [x["file"] for x in body["results"]] == ["c.png", "a.png", "b.png"]
    assert set(body["results"][0]) == {"file", "approved", "rules", "reasons", "time_ms", "error"}
    assert body["results"][0]["approved"] is True


def test_rejects_more_than_20_images():
    _, tc = setup()
    rows = [(f"{i}.png", "X") for i in range(21)]
    r = post(tc, make_zip({n: png() for n, _ in rows}, rows))
    assert r.status_code == 400 and "20" in r.json()["detail"]


def test_missing_manifest_or_file_is_400():
    _, tc = setup()
    assert post(tc, make_zip({"a.png": png()}, None)).status_code == 400
    r = post(tc, make_zip({"a.png": png()}, [("a.png", "A"), ("b.png", "B")]))
    assert r.status_code == 400 and "b.png" in r.json()["detail"]
    r = post(tc, make_zip({"a.png": png(), "extra.png": png()}, [("a.png", "A")]))
    assert r.status_code == 400 and "extra.png" in r.json()["detail"]
    assert post(tc, b"not a zip").status_code == 400


def test_corrupt_image_named_in_400():
    fake, tc = setup()
    r = post(tc, make_zip({"a.png": png(), "x.jpg": b"\x00random"}, [("a.png", "A"), ("x.jpg", "X")]))
    assert r.status_code == 400 and "x.jpg" in r.json()["detail"]
    assert fake.names == []  # fail fast, model never called


def test_accented_item_name_reaches_client():
    fake, tc = setup()
    post(tc, make_zip({"a.png": png()}, [("a.png", "Hambúrguer")], bom=True))
    assert fake.names == ["Hambúrguer"]


def test_vlm_down_returns_503():
    _, tc = setup(VLMUnavailable("down"))
    assert post(tc, make_zip({"a.png": png()}, [("a.png", "A")])).status_code == 503
    assert tc.post("/warmup").status_code == 503


def test_warmup_ok():
    _, tc = setup()
    assert tc.post("/warmup").json() == {"ok": True}


def test_tampered_zip_member_is_400_naming_file():
    _, tc = setup()
    data = bytearray(make_zip({"a.png": png()}, [("a.png", "A")]))
    i = data.index(b"\x89PNG") + 20  # flip bytes inside the stored entry -> CRC mismatch
    data[i] ^= 0xFF
    r = post(tc, bytes(data))
    assert r.status_code == 400 and "a.png" in r.json()["detail"]


def test_empty_manifest_field_is_400():
    _, tc = setup()
    r = post(tc, make_zip({"a.png": png()}, [("a.png", "")]))
    assert r.status_code == 400 and "row 1" in r.json()["detail"]
