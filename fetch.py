"""Explicit opt-in, local-only acquisition for independently authorized researchers."""

import argparse
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from pathlib import Path

import requests
from tgb.utils.info import DATA_URL_DICT

URL = DATA_URL_DICT["tgbl-flight"]
SIZE = 1_281_890_984
ETAG = "0a5a306481a793abf22ba701a1ef87aa"
SHA256 = "673ed605256f7a80945e28023a6b75e1855f0782859de577868856865b50fea9"
CHUNK = 32 << 20
ROOT = Path(".private")
ARCHIVE = ROOT / "tgbl-flight-v2.zip"


def part(start):
    stop = min(start + CHUNK, SIZE) - 1
    path = ROOT / f"segment-{start}.bin"
    if path.exists() and path.stat().st_size == stop - start + 1:
        return path
    for retry in range(4):
        try:
            with requests.get(
                URL,
                headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(15, 90),
            ) as r:
                r.raise_for_status()
                if r.headers.get("Content-Range") != f"bytes {start}-{stop}/{SIZE}":
                    raise ValueError("unexpected byte range")
                if r.headers["ETag"].strip('"') != ETAG:
                    raise ValueError("TGB archive changed")
                with path.open("wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
                if path.stat().st_size == stop - start + 1:
                    return path
        except requests.RequestException:
            if retry == 3:
                raise
        time.sleep(2**retry)
    raise OSError("incomplete range")


def verify(path):
    digest = sha256()
    tag = md5(usedforsecurity=False)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
            tag.update(block)
    if path.stat().st_size != SIZE or tag.hexdigest() != ETAG or digest.hexdigest() != SHA256:
        raise ValueError("archive does not match the expected TGB object")
    with zipfile.ZipFile(path) as z:
        print("archive entries", [(Path(e.filename).name, e.file_size) for e in z.infolist()])
    print("sha256", digest.hexdigest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--authorized",
        action="store_true",
        required=True,
        help="confirm prior permission, does not grant rights or accept terms",
    )
    parser.parse_args()
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True)
    if ARCHIVE.exists():
        verify(ARCHIVE)
        return
    pending = ARCHIVE.with_suffix(".partial")
    with ThreadPoolExecutor(4) as workers, pending.open("wb") as out:
        for path in workers.map(part, range(0, SIZE, CHUNK)):
            out.write(path.read_bytes())
            print(f"{out.tell() / SIZE:.1%}", flush=True)
    verify(pending)
    pending.rename(ARCHIVE)
    for k in range(0, SIZE, CHUNK):
        (ROOT / f"segment-{k}.bin").unlink()


if __name__ == "__main__":
    main()
