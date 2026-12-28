"""Resume UP-DSP-PLD and distinguish storage transfer from catalog validation."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import requests


ROOT = Path(__file__).resolve().parents[1]
API = "https://mozilladatacollective.com/api/datasets/cmmxhw46c00tqnw07xyr94zjk"
ARCHIVE = ROOT / "data/raw/up-dsp-philippine-languages-database-up-d2a7dbb0.tar.gz"
SIZE = 48_991_661_969
SHA256 = "c49023b34d2b371b7c877132667121e0a8a9bdafedfb2e47cef6817e4af60e4d"
# Storage ETag observed from the authorized download on 2026-12-27.
# This is only a transfer check. It cannot resolve a catalog SHA-256 discrepancy.
ETAG = "2cee6d0d516bea8dde37833fe629d644-4673"


def download_url():
    key = os.environ.get("MDC_API_KEY", "").strip()
    local = ROOT / ".mdc-key"
    if not local.is_file():
        local = ROOT / ".mdckey"
    if not key and local.is_file():
        key = local.read_text(encoding="utf-8-sig").strip()
    if not key or len(key.splitlines()) != 1:
        raise SystemExit("After accepting the dataset terms, set MDC_API_KEY or supply .mdc-key.")
    with requests.post(
        API + "/download", headers={"Authorization": f"Bearer {key}"},
        allow_redirects=False, timeout=30,
    ) as response:
        if response.status_code != 200:
            raise SystemExit(f"Mozilla returned HTTP {response.status_code}. Check account access and terms.")
        info = response.json()
    if (info["filename"], int(info["sizeBytes"]), info["checksum"]) != (ARCHIVE.name, SIZE, SHA256):
        raise SystemExit("Mozilla's release metadata changed. Review the new version before proceeding.")
    url = info["downloadUrl"]
    if not url.startswith("https://"):
        raise SystemExit("Expected HTTPS storage.")
    return url


def transfer(part, offset):
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    # Keep the API key separate from the storage request.
    with requests.get(download_url(), stream=True, headers=headers, timeout=(30, 120)) as resp:
        if resp.status_code == 206:
            if resp.headers.get("Content-Range") != f"bytes {offset}-{SIZE - 1}/{SIZE}":
                raise SystemExit("Unexpected byte range. Partial file preserved.")
        elif resp.status_code != 200 or offset:
            raise SystemExit(f"Storage returned HTTP {resp.status_code}. No bytes appended.")
        if resp.headers.get("ETag", "").strip('"') != ETAG:
            raise SystemExit("Storage object changed. No bytes appended.")
        if int(resp.headers.get("Content-Length", SIZE - offset)) != SIZE - offset:
            raise SystemExit("Storage size mismatch. No bytes appended.")
        last = time.monotonic()
        with part.open("ab") as output:
            if output.tell() != offset:
                raise SystemExit("Partial file size changed. Check for another download.")
            for chunk in resp.raw.stream(4 * 1024**2, decode_content=False):
                output.write(chunk)
                if time.monotonic() - last >= 30:
                    print(f"{output.tell() / SIZE:.1%} downloaded", flush=True)
                    last = time.monotonic()


def verify(source):
    sha = hashlib.sha256()
    parts = hashlib.md5(usedforsecurity=False)
    n = 0
    with source.open("rb") as stream:
        while block := stream.read(10 * 1024**2):
            sha.update(block)
            parts.update(hashlib.md5(block, usedforsecurity=False).digest())
            n += 1
    return {
        "metadata_url": API,
        "file": ARCHIVE.name,
        "size_bytes": source.stat().st_size,
        "catalog_checksum": SHA256,
        "local_sha256": sha.hexdigest(),
        "catalog_matches_sha256": sha.hexdigest() == SHA256,
        "storage_etag": ETAG,
        "local_multipart_etag": f"{parts.hexdigest()}-{n}",
        "part_bytes": 10 * 1024**2,
    }


def main():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    part = ARCHIVE.with_suffix(".gz.part")
    source = ARCHIVE if ARCHIVE.exists() else part
    offset = source.stat().st_size if source.exists() else 0
    if source == part and offset < SIZE:
        if shutil.disk_usage(part.parent).free < SIZE - offset:
            raise SystemExit("Insufficient free space for the archive.")
        transfer(part, offset)
    if source.stat().st_size != SIZE:
        raise SystemExit("File size mismatch. For incomplete .part files, rerun to resume.")
    print("Checking storage ETag and catalog checksum...", flush=True)
    report = verify(source)
    report_path = ARCHIVE.with_suffix(".gz.integrity.json")
    if report_path.is_file():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous.get("local_sha256") == report["local_sha256"]:
            report = {**previous, **report}
    report_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if report["local_multipart_etag"] != ETAG:
        raise SystemExit("Storage ETag mismatch. Do not extract this file.")
    if source == part:
        part.rename(ARCHIVE)
    if not report["catalog_matches_sha256"]:
        raise SystemExit("Transfer complete, storage ETag matches. Catalog checksum differs from "
                         "SHA-256. Keep the archive unextracted pending review.")
    print(f"Verified {ARCHIVE}")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, requests.packages.urllib3.exceptions.HTTPError):
        # Network exceptions can include the signed URL.
        raise SystemExit("Network error. Rerun to resume the partial download.") from None
