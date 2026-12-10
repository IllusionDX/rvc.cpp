"""Download the RVC base models used for development and parity tests.

Pulls the required files from the official Hugging Face repository
``lj1995/VoiceConversionWebUI``, verifies their SHA-256 and stores them under
``assets/``. Everything is stdlib only; no torch required.

Usage:
    python tools/fetch_models.py [--dest assets] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

REPO = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/"

# (remote path, size in bytes, sha256 or None when the file is not LFS).
MANIFEST = [
    ("hubert_base/config.json", 1492, None),
    ("hubert_base/preprocessor_config.json", 225, None),
    (
        "hubert_base/pytorch_model.bin",
        189206711,
        "cc8c20f4b90a520757260197a3ff2505705a7adbd20ad9eeaa4e1a9b38442ef5",
    ),
    (
        "rmvpe.pt",
        181184272,
        "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
    ),
    (
        "pretrained_v2/f0G40k.pth",
        73106273,
        "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb",
    ),
]


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(remote: str, dest: str, size: int) -> None:
    url = REPO + remote
    request = urllib.request.Request(url, headers={"User-Agent": "rvc-cpp/0.1"})
    with urllib.request.urlopen(request) as response, open(dest, "wb") as out:
        received = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            received += len(chunk)
            if size:
                pct = 100.0 * received / size
                print(f"\r  {remote}: {pct:5.1f}% ({received}/{size})", end="", flush=True)
        print()


def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Fetch RVC base models.")
    parser.add_argument("--dest", default="assets")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args(argv)

    for remote, size, sha in MANIFEST:
        dest = os.path.join(args.dest, remote.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest), exist_ok=True)

        if os.path.exists(dest) and not args.force:
            if sha is None or _sha256(dest) == sha:
                print(f"present: {remote}")
                continue

        print(f"fetching: {remote}")
        _download(remote, dest, size)

        actual_size = os.path.getsize(dest)
        if size and actual_size != size:
            raise SystemExit(f"size mismatch for {remote}: {actual_size} != {size}")
        if sha is not None:
            actual = _sha256(dest)
            if actual != sha:
                raise SystemExit(f"sha256 mismatch for {remote}:\n  {actual}\n  {sha}")
            print(f"  sha256 ok")
        else:
            print(f"  size ok ({actual_size} bytes)")

    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
