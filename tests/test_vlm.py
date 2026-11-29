import base64
import json

import httpx
import pytest

from menuqa.rules import RULES
from menuqa.vlm import OllamaClient, VLMBadOutput, VLMUnavailable

IMG = b"\x89PNGfake"


def make(handler):
    return OllamaClient(http=httpx.Client(transport=httpx.MockTransport(handler)))


def reply(obj_or_text):
    text = obj_or_text if isinstance(obj_or_text, str) else json.dumps(obj_or_text)
    return httpx.Response(200, json={"message": {"content": text}})


def test_check_sends_schema_with_all_rules_and_temperature_zero():
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return reply({r: True for r in RULES})

    out = make(handler).check(IMG, "Pizza")
    body = bodies[0]
    assert out == {r: True for r in RULES}
    assert body["format"]["required"] == RULES
    assert body["options"]["temperature"] == 0
    assert body["stream"] is False
    assert body["messages"][0]["images"][0] == base64.b64encode(IMG).decode()
    assert "Pizza" in body["messages"][0]["content"]


def test_check_retries_once_then_raises_bad_output():
    calls = []

    def handler(req):
        calls.append(1)
        return reply({"no_text": "yes"})  # missing keys and non-bool

    with pytest.raises(VLMBadOutput):
        make(handler).check(IMG, "Pizza")
    assert len(calls) == 2


def test_check_retry_recovers():
    answers = iter(["not json", {r: False for r in RULES}])
    assert make(lambda req: reply(next(answers))).check(IMG, "x")["no_text"] is False


def test_connection_error_raises_unavailable():
    def handler(req):
        raise httpx.ConnectError("down")

    with pytest.raises(VLMUnavailable):
        make(handler).check(IMG, "Pizza")


def test_explain_schema_only_has_failed_rules():
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return reply({"no_text": "There is a watermark."})

    out = make(handler).explain(IMG, "Pizza", ["no_text"])
    assert bodies[0]["format"]["required"] == ["no_text"]
    assert bodies[0]["options"] == {"temperature": 0, "num_predict": 60}
    assert out == {"no_text": "There is a watermark."}


def test_version():
    assert OllamaClient().version == "qwen2.5vl:7b@v6"
