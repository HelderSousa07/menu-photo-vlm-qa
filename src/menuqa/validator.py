import time
from dataclasses import dataclass, field

from menuqa.vlm import VLMBadOutput


@dataclass
class Verdict:
    approved: bool | None
    rules: dict[str, bool] | None
    reasons: dict[str, str] = field(default_factory=dict)
    time_ms: int = 0
    error: str | None = None


def validate(image: bytes, item_name: str, client) -> Verdict:
    t0 = time.perf_counter()
    ms = lambda: int((time.perf_counter() - t0) * 1000)  # noqa: E731
    try:
        rules = client.check(image, item_name)
    except VLMBadOutput as e:
        return Verdict(None, None, {}, ms(), str(e))
    failed = [r for r, ok in rules.items() if not ok]
    reasons = {}
    if failed:
        try:
            reasons = client.explain(image, item_name, failed)
        except VLMBadOutput:
            pass  # verdict stands without reasons
    return Verdict(not failed, rules, reasons, ms())
