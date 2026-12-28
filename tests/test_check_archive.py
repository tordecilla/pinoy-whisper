import gzip
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_archive import gzip_details


class IntegrityTests(unittest.TestCase):
    def test_gzip_details_and_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory, "sample.tar.gz")
            data = b"test archive"
            packed = gzip.compress(data)
            p.write_bytes(packed)
            self.assertEqual(gzip_details(p), (len(data), hashlib.sha256(data).hexdigest()))
            p.write_bytes(packed[:-5])
            with self.assertRaises(EOFError):
                gzip_details(p)
