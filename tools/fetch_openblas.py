"""Download the official OpenBLAS prebuilt binaries for Windows x64.

OpenBLAS releases ship MinGW-built archives that contain BLAS, LAPACK and
LAPACKE plus headers, which is exactly what FAISS needs. This fetches the
upstream artifact, verifies its SHA-256 and extracts it.

Usage:
    python tools/fetch_openblas.py [--dest third_party/openblas]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
import zipfile

VERSION = "0.3.34"
URL = (
    f"https://github.com/OpenMathLib/OpenBLAS/releases/download/v{VERSION}/"
    f"OpenBLAS-{VERSION}-x64.zip"
)
SHA256 = "e9cb6134541f36c27346d5fc5995652f060fba227cebbbabcbda5a5a44d7c76b"


def _download(url: str, dst: str) -> None:
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as response, open(dst, "wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def _verify(path: str, expected: str) -> None:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise SystemExit(f"sha256 mismatch:\n  expected {expected}\n  actual   {actual}")
    print(f"sha256 ok: {actual}")


def _extract(zip_path: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        # Strip a single top-level directory if the archive wraps everything.
        roots = {name.split("/", 1)[0] for name in names if "/" in name}
        strip = next(iter(roots)) + "/" if len(roots) == 1 else None
        for name in names:
            rel = name[len(strip):] if strip and name.startswith(strip) else name
            if not rel or rel.endswith("/"):
                continue
            target = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as out:
                out.write(src.read())
    print(f"extracted to {dest}")


def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Fetch the official OpenBLAS prebuilt (Windows x64).")
    parser.add_argument("--dest", default=os.path.join("third_party", "openblas"))
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, f"openblas-{VERSION}.zip")
        _download(URL, archive)
        _verify(archive, SHA256)
        _extract(archive, args.dest)

    print("include:", os.path.join(args.dest, "include"))
    print("lib:    ", os.path.join(args.dest, "lib"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
