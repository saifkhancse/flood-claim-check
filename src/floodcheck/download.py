"""Fetch every external input listed in config/sources.json into data/raw/.

Nothing fetched here is committed. Files are skipped when already present with the
expected size. Interrupted downloads resume from the .part file (HTTP Range) and are
retried with backoff. A manifest (url, bytes, sha256, licence) is written after each
source so a failure halfway still leaves a record of what is in place.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SOURCES = ROOT / "config" / "sources.json"
HEADERS = {"User-Agent": "flood-claim-check/0.1 (research prototype)"}
TIMEOUT = (30, 300)  # connect, read
RETRIES = 6


def load_sources(path: Path = SOURCES) -> dict[str, dict]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    flat = {}
    for group, items in cfg.items():
        if group.startswith("_"):
            continue
        for name, meta in items.items():
            if name in flat:
                raise ValueError(f"duplicate source name {name}")
            flat[name] = {**meta, "group": group}
    return flat


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def remote_size(url: str) -> int:
    head = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=TIMEOUT)
    head.raise_for_status()
    return int(head.headers.get("Content-Length", 0))


def _download(url: str, tmp: Path, size: int) -> None:
    """Download to tmp, resuming from whatever is already there."""
    have = tmp.stat().st_size if tmp.exists() else 0
    if size and have > size:
        tmp.unlink()
        have = 0
    hdrs = dict(HEADERS)
    if have:
        hdrs["Range"] = f"bytes={have}-"
    with requests.get(url, headers=hdrs, stream=True, timeout=TIMEOUT) as r:
        r.raise_for_status()
        mode = "ab" if have and r.status_code == 206 else "wb"
        with tmp.open(mode) as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def fetch(name: str, meta: dict, force: bool = False) -> Path:
    url = meta["url"]
    dest = RAW / meta["group"] / meta.get("file", Path(url.split("?")[0]).name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(url)
    if dest.exists() and not force and (size == 0 or dest.stat().st_size == size):
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    if force and tmp.exists():
        tmp.unlink()
    for attempt in range(1, RETRIES + 1):
        try:
            _download(url, tmp, size)
            if not size or tmp.stat().st_size == size:
                break
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"  {name}: attempt {attempt} failed ({type(e).__name__}), retrying",
                  file=sys.stderr)
        time.sleep(min(60, 5 * 2 ** (attempt - 1)))
    else:
        raise IOError(f"{name}: gave up after {RETRIES} attempts")
    if size and tmp.stat().st_size != size:
        raise IOError(f"{name}: got {tmp.stat().st_size} bytes, expected {size}")
    tmp.replace(dest)
    return dest


def safe_members(z: zipfile.ZipFile) -> list[str]:
    names = z.namelist()
    for member in names:
        p = Path(member)
        if member.startswith(("/", "\\")) or p.is_absolute() or ".." in p.parts or ":" in member:
            raise ValueError(f"unsafe zip member {member}")
    return names


def unpack(path: Path) -> Path:
    if path.suffix != ".zip":
        return path
    out = path.with_suffix("")
    if not out.exists():
        with zipfile.ZipFile(path) as z:
            safe_members(z)
            z.extractall(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="*", help="subset of source names (default: all)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    sources = load_sources()
    names = args.names or list(sources)
    unknown = [n for n in names if n not in sources]
    if unknown:
        ap.error(f"unknown sources: {unknown}")
    manifest_path = RAW / "manifest.json"
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    failed = []
    for name in names:
        meta = sources[name]
        try:
            path = fetch(name, meta, args.force)
            unpack(path)
        except Exception as e:  # keep going, report at the end
            failed.append(name)
            print(f"{name:16s} FAILED  {e}", file=sys.stderr)
            continue
        manifest[name] = {"url": meta["url"], "file": path.relative_to(ROOT).as_posix(),
                          "bytes": path.stat().st_size, "sha256": sha256(path),
                          "licence": meta["licence"]}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"{name:16s} {path.stat().st_size/1e6:8.1f} MB  ok")
    if failed:
        print(f"failed: {failed}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
