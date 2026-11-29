import csv
import io
import zipfile
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from menuqa.validator import validate
from menuqa.vlm import OllamaClient, VLMUnavailable

MAX_IMAGES = 20
MANIFEST = "manifest.csv"


def _bad(msg: str) -> HTTPException:
    return HTTPException(400, msg)


def _read_batch(raw: bytes) -> list[tuple[str, str, bytes]]:
    """Fully validate the zip; return (file, item_name, bytes) in manifest order."""
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        raise _bad("batch is not a valid zip")
    names = {n for n in z.namelist() if not n.endswith("/")}
    if MANIFEST not in names:
        raise _bad(f"{MANIFEST} missing from zip")
    images = names - {MANIFEST}
    if len(images) > MAX_IMAGES:
        raise _bad(f"at most {MAX_IMAGES} images per batch, got {len(images)}")
    try:
        with z.open(MANIFEST) as f:
            rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")))
        manifest = [(r["file"], r["item_name"]) for r in rows]
    except (UnicodeDecodeError, KeyError, TypeError):
        raise _bad(f"{MANIFEST} must be UTF-8 with columns file,item_name")
    for n, (f, item) in enumerate(manifest, 1):
        if not f or not item:
            raise _bad(f"{MANIFEST} row {n} has empty file or item_name")
    listed = {f for f, _ in manifest}
    if len(listed) != len(manifest):
        raise _bad(f"{MANIFEST} lists a file more than once")
    for f in sorted(listed - images):
        raise _bad(f"file in manifest not found in zip: {f}")
    for f in sorted(images - listed):
        raise _bad(f"image in zip not listed in manifest: {f}")
    batch = []
    for f, item in manifest:
        try:
            data = z.read(f)
            Image.open(io.BytesIO(data)).verify()
        except Exception:
            raise _bad(f"cannot open image: {f}")
        batch.append((f, item, data))
    return batch


def create_app(client) -> FastAPI:
    app = FastAPI(title="menuqa")

    @app.exception_handler(VLMUnavailable)
    def _unavailable(request, exc):
        return JSONResponse({"detail": f"VLM unavailable: {exc}"}, status_code=503)

    @app.post("/validate")
    def validate_batch(batch: UploadFile):
        items = _read_batch(batch.file.read())
        results = []  # sequential on purpose: one GPU
        for f, item, data in items:
            results.append({"file": f, **asdict(validate(data, item, client))})
        return {"validator_version": client.version, "results": results}

    @app.post("/warmup")
    def warmup():
        client.warmup()
        return {"ok": True}

    return app


app = create_app(OllamaClient())  # constructing the client does not contact Ollama
