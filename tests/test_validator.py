import pytest

from menuqa.rules import RULES
from menuqa.validator import validate
from menuqa.vlm import VLMBadOutput, VLMUnavailable


class FakeClient:
    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.explained = result, exc, []

    def check(self, image, item_name):
        if self.exc:
            raise self.exc
        return self.result

    def explain(self, image, item_name, failed):
        self.explained.append(failed)
        return {r: f"{r} failed" for r in failed}


def test_validate_all_pass_skips_explain():
    c = FakeClient({r: True for r in RULES})
    v = validate(b"x", "Pizza", c)
    assert v.approved is True and v.reasons == {} and v.error is None
    assert c.explained == []


def test_validate_failed_rule_gets_reason():
    c = FakeClient({**{r: True for r in RULES}, "no_hands": False})
    v = validate(b"x", "Pizza", c)
    assert v.approved is False
    assert v.reasons == {"no_hands": "no_hands failed"}
    assert v.rules["no_hands"] is False and v.time_ms >= 0


def test_validate_bad_output_becomes_error_verdict():
    v = validate(b"x", "Pizza", FakeClient(exc=VLMBadOutput("bad")))
    assert v.approved is None and v.rules is None and v.error


def test_validate_unavailable_propagates():
    with pytest.raises(VLMUnavailable):
        validate(b"x", "Pizza", FakeClient(exc=VLMUnavailable("down")))
