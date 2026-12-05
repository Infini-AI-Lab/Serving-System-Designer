#!/usr/bin/env python3
"""The host sync's extraction (runner/run.py extract_copy):

1. A file shared by two host paths (a hard link) is written apart: neither path's bytes reach the other.
2. A read-only file already on the host (git's objects are 0444) is replaced, not opened in place, and a read-only
   parent directory does not block extraction.

    python3 runner/test_extract_copy.py
"""
import io
import os
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402


def tgz(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data, mode in files:
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), mode, time.time()
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class ExtractCopy(unittest.TestCase):
    def test_shared_inode_written_apart(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, "a.json"), Path(d, "b.json")
            a.write_text("A")
            os.link(a, b)
            run.extract_copy(tgz([("a.json", b"new A", 0o644)]), d)
            self.assertEqual(a.read_text(), "new A")
            self.assertEqual(b.read_text(), "A")

    def test_read_only_file_and_parent_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            obj = Path(d, "objects", "ab", "cdef")
            obj.parent.mkdir(parents=True)
            obj.write_bytes(b"old")
            os.chmod(obj, 0o444)
            os.chmod(obj.parent, 0o555)
            try:
                run.extract_copy(tgz([("objects/ab/cdef", b"object", 0o444), ("objects/ab/0123", b"other", 0o444)]), d)
                self.assertEqual(obj.read_bytes(), b"object")
                self.assertEqual(Path(d, "objects", "ab", "0123").read_bytes(), b"other")
            finally:
                for root, dirs, _ in os.walk(d):
                    for x in dirs:
                        os.chmod(os.path.join(root, x), 0o755)


if __name__ == "__main__":
    unittest.main(verbosity=2)
