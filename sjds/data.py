"""Reconstruct the exact Adult input without shipping individual records."""

import hashlib
import io
from urllib.request import urlopen
from zipfile import ZipFile

from .paths import DATA, DIGEST

URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"


def prepare(data):
    with ZipFile(io.BytesIO(data)) as archive:
        return b"\n".join(
            line.replace(b", ", b",").rstrip(b".")
            for name in ("adult.data", "adult.test")
            for line in archive.read(name).splitlines()
            if line and not line.startswith(b"|")
        )


def download():
    if DATA.exists():
        if hashlib.sha256(DATA.read_bytes()).hexdigest() != DIGEST:
            raise ValueError(f"Unexpected checksum. Leaving {DATA} unchanged.")
    else:
        with urlopen(URL, timeout=90) as res:
            content = prepare(res.read())
        if hashlib.sha256(content).hexdigest() != DIGEST:
            raise ValueError("Input checksum mismatch. Check the UCI archive.")
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_bytes(content)
    print(f"Adult ready: {DATA} ({DIGEST})")


if __name__ == "__main__":
    download()
