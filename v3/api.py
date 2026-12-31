import json, os, urllib.request, urllib.error

ROOT = "https://openrouter.ai/api/v1/"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _api_key():
    name = "OPENROUTER_API_KEY_BTS"
    key = os.environ.get(name, "").strip()
    if key or os.name != "nt":
        return key
    # A running Windows app may predate a user environment update.
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as user:
            value, _ = winreg.QueryValueEx(user, name)
            return value.strip() if isinstance(value, str) else ""
    except OSError:
        return ""


def request(path, payload=None):
    key = _api_key()
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY_BTS unavailable. No authenticated request sent."
        )
    req = urllib.request.Request(
        ROOT + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"OpenRouter HTTP {error.code}. Response body withheld."
        ) from None
    except (OSError, ValueError):
        raise RuntimeError("OpenRouter connection or decoding failed.") from None
