import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import download_pld as pld


class TestDownload(unittest.TestCase):
    def test_resume_and_storage_checks(self):
        payload = b"synthetic fixture"
        part_hash = hashlib.md5(payload, usedforsecurity=False).digest()
        etag = hashlib.md5(part_hash, usedforsecurity=False).hexdigest() + "-1"
        with tempfile.TemporaryDirectory() as folder, patch.multiple(
            pld, ETAG=etag, SIZE=len(payload), SHA256=hashlib.sha256(payload).hexdigest()
        ):
            part = Path(folder) / "fixture.part"
            part.write_bytes(payload[:4])
            response = MagicMock()
            response.__enter__.return_value = response
            response.headers = {"Content-Range": f"bytes 4-{len(payload)-1}/{len(payload)}",
                                "ETag": f'"{etag}"'}
            response.raw.stream.return_value = iter([payload[4:]])
            with patch.object(pld, "download_url", return_value="https://example.org/"), \
                    patch.object(pld.requests, "get", return_value=response) as get:
                response.status_code = 200
                with self.assertRaises(SystemExit):
                    pld.transfer(part, 4)
                self.assertEqual(part.read_bytes(), payload[:4])
                response.status_code = 206
                pld.transfer(part, 4)
                self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=4-")
            report = pld.verify(part)
            self.assertTrue(report["catalog_matches_sha256"])
            self.assertEqual(report["local_multipart_etag"], etag)
            part.write_bytes(b"damaged")
            self.assertFalse(pld.verify(part)["catalog_matches_sha256"])
