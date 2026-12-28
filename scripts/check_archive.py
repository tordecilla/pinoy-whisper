"""Generate the two additional integrity fields needed by index_pld.py."""
import argparse
import gzip
import hashlib
import json

from download_pld import ARCHIVE, ETAG, SIZE, verify

# These describe the particular local training input. They are not publisher signatures.
MEASURED = "e8332eda8918fc5fed2b99dfa2e61c3a780263b08a78f2fd199df9b96ccd4181"
TAR_HASH = "7924f64dbd7b556f029c07d1862dbf7ea9f7bbe2bc321d3684fc1b8badfaaf5c"
TAR_BYTES = 66_173_675_520


def gzip_details(archive):
    checksum = hashlib.sha256()
    size = 0
    with gzip.open(archive, "rb") as stream:
        while block := stream.read(4 * 1024**2):
            size += len(block)
            if size > TAR_BYTES:
                raise ValueError("Uncompressed size exceeds the reference copy")
            checksum.update(block)
    return size, checksum.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reviewed-sha256", required=True, help="Independently reviewed archive digest")
    args = cli.parse_args()
    if ARCHIVE.stat().st_size != SIZE:
        cli.error("Unexpected archive size")
    report = verify(ARCHIVE)
    if not (report["local_sha256"] == MEASURED == args.reviewed_sha256.lower()
            and report["local_multipart_etag"] == ETAG):
        cli.error("Archive or reviewed digest differs from the original experiment")
    if gzip_details(ARCHIVE) != (TAR_BYTES, TAR_HASH):
        cli.error("Unexpected uncompressed tar")
    path = ARCHIVE.with_suffix(".gz.integrity.json")
    report.update(uncompressed_tar_bytes=TAR_BYTES, uncompressed_tar_sha256=TAR_HASH,
                  gzip_crc_and_length_valid=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    print("Matches the reference run. The catalog checksum discrepancy remains unresolved.")


if __name__ == "__main__":
    main()
