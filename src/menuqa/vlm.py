import base64
import io
import json

import httpx

from menuqa.rules import RULES, RULE_TEXT

PROMPT_VERSION = "v6"


class VLMUnavailable(Exception):
    pass


class VLMBadOutput(Exception):
    pass


def _schema(keys: list[str], typ: str) -> dict:
    return {
        "type": "object",
        "properties": {k: {"type": typ} for k in keys},
        "required": keys,
    }


class OllamaClient:
    def __init__(self, model="qwen2.5vl:7b", url="http://localhost:11434", http: httpx.Client | None = None):
        self.model, self.url = model, url.rstrip("/")
        self.http = http or httpx.Client()

    @property
    def version(self) -> str:
        return f"{self.model}@{PROMPT_VERSION}"

    def _chat(self, prompt: str, image: bytes, schema: dict, timeout: float = 120, options: dict | None = None) -> dict:
        body = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, **(options or {})},
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(image).decode()]}],
        }
        try:
            r = self.http.post(f"{self.url}/api/chat", json=body, timeout=timeout)
            r.raise_for_status()
            content = r.json()["message"]["content"]
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            raise VLMUnavailable(str(e)) from e
        except (ValueError, KeyError) as e:
            raise VLMBadOutput(f"unexpected response: {e}") from e
        try:
            data = json.loads(content)
        except ValueError as e:
            raise VLMBadOutput(f"not JSON: {content!r}") from e
        if not isinstance(data, dict):
            raise VLMBadOutput(f"not an object: {content!r}")
        return data

    def check(self, image: bytes, item_name: str, timeout: float = 120) -> dict[str, bool]:
        rules = "\n".join(f"- {r}: {RULE_TEXT[r]}" for r in RULES)
        prompt = (
            "You are a reviewer of food photos for a delivery app menu.\n"
            f'The menu item is named: "{item_name}".\n'
            f"For each rule, answer true if the photo complies, false otherwise:\n{rules}"
        )
        for attempt in range(2):
            try:
                data = self._chat(prompt, image, _schema(RULES, "boolean"), timeout)
            except VLMBadOutput:
                if attempt:
                    raise
                continue
            if all(isinstance(data.get(r), bool) for r in RULES):
                return {r: data[r] for r in RULES}
        raise VLMBadOutput(f"invalid rule answers: {data!r}")

    def explain(self, image: bytes, item_name: str, failed: list[str]) -> dict[str, str]:
        rules = "\n".join(f"- {r}: {RULE_TEXT[r]}" for r in failed)
        prompt = (
            "You are a reviewer of food photos for a delivery app menu.\n"
            f'The menu item is named: "{item_name}".\n'
            f"This photo violates the rules below. For each, give one short sentence (at most 15 words) saying why:\n{rules}"
        )
        data = self._chat(prompt, image, _schema(failed, "string"), options={"num_predict": 60 * len(failed)})
        return {r: str(data[r]) for r in failed if r in data}

    def warmup(self) -> None:
        from PIL import Image  # shortcut: assumes Pillow is installed, swap for a static PNG if not

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buf, "PNG")
        try:
            self.check(buf.getvalue(), "warmup", timeout=300)
        except VLMBadOutput:
            pass
