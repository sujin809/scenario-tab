"""Optional paid inference. Only invoked by the explicit live command."""

import json
import os
import urllib.request
from urllib.error import HTTPError


def request(path, body):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("Set OPENROUTER_API_KEY in your environment.")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/" + path,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        data=json.dumps(body).encode(),
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            return json.load(res)
    except HTTPError as exc:
        raise RuntimeError(f"OpenRouter HTTP {exc.code}") from None
