"""Download the pinned public Qwen model outside the Git repository."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
BASE = f"https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{REVISION}"
CHECKSUMS = json.loads(Path(__file__).with_name("qwen3.sha256.json").read_text())


def verify(path, expected):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in CHECKSUMS.items():
        path = root / name
        if not path.exists():
            tmp = path.with_suffix(".partial")
            print("Downloading", name, flush=True)
            urllib.request.urlretrieve(f"{BASE}/{name}", tmp)
            if not verify(tmp, expected):
                raise ValueError(f"Checksum mismatch for {tmp}")
            tmp.replace(path)
        elif not verify(path, expected):
            raise ValueError(f"Unexpected file at {path}. Move it aside before downloading.")
        print("Verified", name)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
